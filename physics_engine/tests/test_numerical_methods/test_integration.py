"""
Tests for physics_engine.numerical_methods.integration
=======================================================

Tests cover correctness, error estimates, convergence behaviour, and physics
application wrappers.  All numerical tolerances are justified in comments.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from scipy.special import erf

from physics_engine.numerical_methods.integration import (
    trapezoidal_rule,
    simpsons_rule,
    gaussian_quadrature,
    monte_carlo_integration,
    integrate_gaussian_probability,
    compute_partition_function,
    estimate_pi_monte_carlo,
)
from physics_engine._types import PhysicsResult


# ---------------------------------------------------------------------------
# Helper integrands
# ---------------------------------------------------------------------------

def _x_sq(x: float) -> float:
    return x * x


def _sin(x: float) -> float:
    return math.sin(x)


def _x5(x: float) -> float:
    return x ** 5


def _exp_neg_x2(x: float) -> float:
    return math.exp(-x * x)


# ---------------------------------------------------------------------------
# 1. trapezoidal_rule
# ---------------------------------------------------------------------------

class TestTrapezoidalRule:

    def test_returns_physics_result(self):
        res = trapezoidal_rule(_x_sq, 0.0, 1.0, n=1000)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "trapezoidal_rule"

    def test_x_sq_accuracy(self):
        """∫₀¹ x² dx = 1/3. Trapezoidal n=1000: O(h²)=O(1e-6). Require < 1e-6."""
        res = trapezoidal_rule(_x_sq, 0.0, 1.0, n=1000)
        assert abs(res.numerical_result - 1.0 / 3.0) < 1e-6

    def test_x_sq_error_estimate_small(self):
        """Richardson error estimate for x² should also be < 1e-6 at n=1000."""
        res = trapezoidal_rule(_x_sq, 0.0, 1.0, n=1000)
        assert res.error_estimate is not None
        assert res.error_estimate < 1e-6

    def test_sin_integral(self):
        """∫₀^π sin(x) dx = 2. Trapezoidal n=1000: error O(h²) ~ 3e-7 < 1e-5."""
        res = trapezoidal_rule(_sin, 0.0, math.pi, n=1000)
        assert abs(res.numerical_result - 2.0) < 1e-5

    def test_arrays_populated(self):
        res = trapezoidal_rule(_x_sq, 0.0, 1.0, n=100)
        assert "x" in res.arrays
        assert "f_values" in res.arrays
        assert len(res.arrays["x"]) == 101   # n+1 points
        assert len(res.arrays["f_values"]) == 101

    def test_error_estimate_nonnegative(self):
        res = trapezoidal_rule(_x_sq, 0.0, 1.0, n=100)
        assert res.error_estimate >= 0.0

    def test_accuracy_statement_set(self):
        res = trapezoidal_rule(_x_sq, 0.0, 1.0, n=100)
        assert res.accuracy_statement != ""

    def test_convergence_order_2(self):
        """Halving h should reduce the error by ~4 (O(h²) method)."""
        r1 = trapezoidal_rule(_x_sq, 0.0, 1.0, n=100)
        r2 = trapezoidal_rule(_x_sq, 0.0, 1.0, n=200)
        e1 = abs(r1.numerical_result - 1.0 / 3.0)
        e2 = abs(r2.numerical_result - 1.0 / 3.0)
        # For x² the trapezoidal error is exactly -(b-a)*h²/12 * f''(xi)
        # f''(x)=2 => ratio should be close to 4
        assert e1 / e2 > 3.0


# ---------------------------------------------------------------------------
# 2. simpsons_rule
# ---------------------------------------------------------------------------

class TestSimpsonsRule:

    def test_returns_physics_result(self):
        res = simpsons_rule(_x_sq, 0.0, 1.0, n=1000)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "simpsons_rule"

    def test_x_sq_accuracy(self):
        """∫₀¹ x² dx = 1/3. Simpson n=1000: O(h⁴)~1e-12. Require < 1e-9."""
        res = simpsons_rule(_x_sq, 0.0, 1.0, n=1000)
        assert abs(res.numerical_result - 1.0 / 3.0) < 1e-9

    def test_x_sq_error_estimate_small(self):
        """Richardson error estimate for x² (polynomial) should be < 1e-9 at n=1000."""
        res = simpsons_rule(_x_sq, 0.0, 1.0, n=1000)
        assert res.error_estimate is not None
        assert res.error_estimate < 1e-9

    def test_sin_integral(self):
        """∫₀^π sin(x) dx = 2. Simpson n=1000: O(h⁴) error ~ 1e-12 < 1e-11."""
        res = simpsons_rule(_sin, 0.0, math.pi, n=1000)
        assert abs(res.numerical_result - 2.0) < 1e-11

    def test_odd_n_raises(self):
        """n odd must raise ValueError."""
        with pytest.raises(ValueError, match="even"):
            simpsons_rule(_x_sq, 0.0, 1.0, n=999)

    def test_odd_n_value_error_message(self):
        with pytest.raises(ValueError):
            simpsons_rule(_x_sq, 0.0, 1.0, n=1)

    def test_arrays_populated(self):
        res = simpsons_rule(_x_sq, 0.0, 1.0, n=100)
        assert "x" in res.arrays
        assert "f_values" in res.arrays
        assert len(res.arrays["x"]) == 101

    def test_exact_for_cubic(self):
        """Simpson is exact for polynomials up to degree 3: ∫₀¹ x³ dx = 1/4."""
        def f(x): return x ** 3
        res = simpsons_rule(f, 0.0, 1.0, n=2)  # minimal n=2
        assert abs(res.numerical_result - 0.25) < 1e-14

    def test_better_than_trapezoidal(self):
        """Simpson should be much more accurate than trapezoidal at same n."""
        r_trap = trapezoidal_rule(_x_sq, 0.0, 1.0, n=100)
        r_simp = simpsons_rule(_x_sq, 0.0, 1.0, n=100)
        e_trap = abs(r_trap.numerical_result - 1.0 / 3.0)
        e_simp = abs(r_simp.numerical_result - 1.0 / 3.0)
        assert e_simp < e_trap


# ---------------------------------------------------------------------------
# 3. gaussian_quadrature
# ---------------------------------------------------------------------------

class TestGaussianQuadrature:

    def test_returns_physics_result(self):
        res = gaussian_quadrature(_x_sq, 0.0, 1.0)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "gaussian_quadrature"

    def test_x5_exact(self):
        """∫₀¹ x⁵ dx = 1/6. Gauss-Legendre n=6 is exact for degree ≤ 2*6-1=11.
        Require |result - 1/6| < 1e-14 (machine precision)."""
        res = gaussian_quadrature(_x5, 0.0, 1.0, n_points=6)
        assert abs(res.numerical_result - 1.0 / 6.0) < 1e-14

    def test_arrays_populated(self):
        n = 8
        res = gaussian_quadrature(_x_sq, 0.0, 1.0, n_points=n)
        assert "nodes" in res.arrays
        assert "weights" in res.arrays
        assert len(res.arrays["nodes"]) == n
        assert len(res.arrays["weights"]) == n

    def test_n_function_evaluations_scalar(self):
        n = 7
        res = gaussian_quadrature(_x_sq, 0.0, 1.0, n_points=n)
        assert "n_function_evaluations" in res.scalars
        assert res.scalars["n_function_evaluations"] == n

    def test_exp_neg_x2(self):
        """∫₀¹ exp(-x²) dx. Compare to high-accuracy scipy reference.
        Using n_points=20 should give at least 1e-10 accuracy."""
        # Reference: use scipy erf — ∫₀¹ exp(-x²)dx = (sqrt(pi)/2)*erf(1)
        ref_val = (math.sqrt(math.pi) / 2.0) * float(erf(1.0))
        res = gaussian_quadrature(_exp_neg_x2, 0.0, 1.0, n_points=20)
        assert abs(res.numerical_result - ref_val) < 1e-10

    def test_nodes_in_range(self):
        """Mapped nodes must lie in [a, b]."""
        a, b = 2.0, 5.0
        res = gaussian_quadrature(_x_sq, a, b, n_points=5)
        nodes = np.array(res.arrays["nodes"])
        assert np.all(nodes >= a - 1e-14)
        assert np.all(nodes <= b + 1e-14)

    def test_weights_positive_for_standard_interval(self):
        """Gauss-Legendre weights are always positive."""
        res = gaussian_quadrature(_x_sq, -1.0, 1.0, n_points=5)
        weights = np.array(res.arrays["weights"])
        assert np.all(weights > 0)

    def test_error_estimate_nonnegative(self):
        res = gaussian_quadrature(_x_sq, 0.0, 1.0, n_points=5)
        assert res.error_estimate is not None
        assert res.error_estimate >= 0.0


# ---------------------------------------------------------------------------
# 4. monte_carlo_integration
# ---------------------------------------------------------------------------

class TestMonteCarloIntegration:

    def test_returns_physics_result(self):
        res = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=100_000, seed=42)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "monte_carlo_integration"

    def test_x_sq_within_3sigma(self):
        """∫₀¹ x² dx = 1/3. With n=100000, seed=42: |result - 1/3| < 3*error_estimate."""
        res = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=100_000, seed=42)
        assert abs(res.numerical_result - 1.0 / 3.0) < 3 * res.error_estimate

    def test_error_decreases_with_n(self):
        """Larger n -> smaller statistical error: assert error ∝ 1/sqrt(n)."""
        r_small = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=10_000, seed=0)
        r_large = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=100_000, seed=0)
        # ratio of errors should be ~sqrt(10) ≈ 3.16
        ratio = r_small.error_estimate / r_large.error_estimate
        assert ratio > 2.0  # strictly larger error for smaller n

    def test_error_proportional_inv_sqrt_n(self):
        """Check 1/sqrt(n) scaling: error(n) / error(4n) ~ 2."""
        r1 = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=10_000, seed=7)
        r2 = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=40_000, seed=7)
        ratio = r1.error_estimate / r2.error_estimate
        # Expect ratio ~ sqrt(4) = 2, allow generous margin
        assert 1.5 < ratio < 3.0

    def test_scalars_present(self):
        res = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=1000, seed=1)
        assert "n_samples" in res.scalars
        assert "std_f" in res.scalars
        assert res.scalars["n_samples"] == 1000.0

    def test_cumulative_estimate_shape(self):
        """cumulative_estimate is recorded every 1000 samples."""
        n = 5000
        res = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=n, seed=3)
        cum = res.arrays["cumulative_estimate"]
        # 5 checkpoints: 1000, 2000, 3000, 4000, 5000
        assert len(cum) == 5

    def test_cumulative_estimate_present(self):
        res = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=10_000, seed=2)
        assert "cumulative_estimate" in res.arrays
        assert len(res.arrays["cumulative_estimate"]) > 0

    def test_seed_reproducibility(self):
        r1 = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=5000, seed=99)
        r2 = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=5000, seed=99)
        assert r1.numerical_result == r2.numerical_result

    def test_error_estimate_positive(self):
        res = monte_carlo_integration(_x_sq, 0.0, 1.0, n_samples=1000, seed=1)
        assert res.error_estimate > 0.0


# ---------------------------------------------------------------------------
# 5. integrate_gaussian_probability
# ---------------------------------------------------------------------------

class TestIntegrateGaussianProbability:

    def test_returns_physics_result(self):
        res = integrate_gaussian_probability()
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "integrate_gaussian_probability"

    def test_std_normal_68_rule(self):
        """P(-1 ≤ X ≤ 1) for N(0,1) ≈ 0.6827. Require error_vs_analytical < 1e-8."""
        res = integrate_gaussian_probability(mu=0.0, sigma=1.0, a=-1.0, b=1.0,
                                             method="gaussian_quadrature", n=100)
        expected = 0.5 * (float(erf(1.0 / math.sqrt(2))) -
                          float(erf(-1.0 / math.sqrt(2))))
        assert abs(res.numerical_result - expected) < 1e-8
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-8

    def test_analytical_value_set(self):
        res = integrate_gaussian_probability(mu=0.0, sigma=1.0, a=-2.0, b=2.0)
        assert res.analytical_value is not None

    def test_total_probability_approaches_1(self):
        """P(-10σ ≤ X ≤ 10σ) should be extremely close to 1."""
        res = integrate_gaussian_probability(mu=0.0, sigma=1.0, a=-10.0, b=10.0,
                                             method="gaussian_quadrature", n=50)
        assert abs(res.numerical_result - 1.0) < 1e-8

    def test_plot_exists(self):
        """A PNG plot must be written to disk."""
        res = integrate_gaussian_probability()
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_error_vs_analytical_set(self):
        res = integrate_gaussian_probability()
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical >= 0.0

    def test_assumptions_present(self):
        res = integrate_gaussian_probability()
        assert len(res.assumptions) >= 2

    def test_trapezoidal_method(self):
        res = integrate_gaussian_probability(mu=0.0, sigma=1.0, a=-1.0, b=1.0,
                                             method="trapezoidal", n=10000)
        expected = 0.5 * (float(erf(1.0 / math.sqrt(2))) -
                          float(erf(-1.0 / math.sqrt(2))))
        assert abs(res.numerical_result - expected) < 1e-6

    def test_simpsons_method(self):
        res = integrate_gaussian_probability(mu=0.0, sigma=1.0, a=-1.0, b=1.0,
                                             method="simpsons_rule", n=1000)
        expected = 0.5 * (float(erf(1.0 / math.sqrt(2))) -
                          float(erf(-1.0 / math.sqrt(2))))
        assert abs(res.numerical_result - expected) < 1e-9

    def test_non_zero_mu(self):
        """P(mu - sigma ≤ X ≤ mu + sigma) = P(-1 ≤ Z ≤ 1) regardless of mu."""
        mu, sigma = 3.5, 2.0
        res = integrate_gaussian_probability(mu=mu, sigma=sigma,
                                             a=mu - sigma, b=mu + sigma,
                                             method="gaussian_quadrature", n=50)
        expected = 0.5 * (float(erf(1.0 / math.sqrt(2))) -
                          float(erf(-1.0 / math.sqrt(2))))
        assert abs(res.numerical_result - expected) < 1e-8


# ---------------------------------------------------------------------------
# 6. compute_partition_function
# ---------------------------------------------------------------------------

class TestComputePartitionFunction:

    def _harmonic_levels(self, n_max: int = 10, hbar_omega_eV: float = 0.1):
        """E_n = n * hbar_omega for n = 0, 1, ..., n_max."""
        return np.arange(n_max + 1) * hbar_omega_eV

    def test_returns_physics_result(self):
        levels = self._harmonic_levels()
        res = compute_partition_function(levels, temperature_K=300.0)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "compute_partition_function"

    def test_partition_function_matches_manual(self):
        """Z = sum_n exp(-E_n/kBT) must match numpy direct calculation."""
        levels = self._harmonic_levels(n_max=10, hbar_omega_eV=0.1)
        T = 300.0
        kB = 8.617333e-5
        kBT = kB * T
        Z_expected = float(np.sum(np.exp(-levels / kBT)))
        res = compute_partition_function(levels, temperature_K=T)
        assert abs(res.numerical_result - Z_expected) / Z_expected < 1e-10

    def test_mean_energy_positive(self):
        """<E> = (1/Z) sum_n E_n exp(-E_n/kBT) must be positive for positive levels."""
        levels = self._harmonic_levels(n_max=10, hbar_omega_eV=0.1)
        res = compute_partition_function(levels, temperature_K=300.0)
        assert res.scalars["mean_energy_eV"] > 0.0

    def test_free_energy_negative(self):
        """F = -kBT ln(Z) < 0 when Z > 1 (which it always is for multiple levels)."""
        levels = self._harmonic_levels(n_max=10, hbar_omega_eV=0.1)
        res = compute_partition_function(levels, temperature_K=300.0)
        assert res.scalars["free_energy_eV"] < 0.0

    def test_entropy_in_scalars(self):
        """Entropy S = (<E> - F) / T must be in scalars."""
        levels = self._harmonic_levels(n_max=5, hbar_omega_eV=0.05)
        res = compute_partition_function(levels, temperature_K=500.0)
        assert "entropy_eV_per_K" in res.scalars

    def test_entropy_positive(self):
        """Thermodynamic entropy S >= 0 (for our energy range S > 0)."""
        levels = self._harmonic_levels(n_max=10, hbar_omega_eV=0.1)
        res = compute_partition_function(levels, temperature_K=300.0)
        assert res.scalars["entropy_eV_per_K"] >= 0.0

    def test_plot_exists(self):
        levels = self._harmonic_levels()
        res = compute_partition_function(levels, temperature_K=300.0)
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_assumptions_present(self):
        levels = self._harmonic_levels()
        res = compute_partition_function(levels, temperature_K=300.0)
        assert len(res.assumptions) >= 3
        assumption_text = " ".join(res.assumptions).lower()
        assert "boltzmann" in assumption_text

    def test_high_temperature_limit(self):
        """At very high T, all Boltzmann weights approach 1, so Z -> n_levels."""
        levels = np.array([0.0, 0.1, 0.2, 0.3])  # small spacing
        T_high = 1e8  # extremely high T: kBT >> 0.3 eV
        res = compute_partition_function(levels, temperature_K=T_high)
        # All weights ~ 1 => Z ~ n_levels = 4
        assert abs(res.numerical_result - 4.0) < 0.01

    def test_single_level(self):
        """For a single energy level, Z = exp(-E/kBT), F = E."""
        E0 = 0.5  # eV
        T = 300.0
        kB = 8.617333e-5
        kBT = kB * T
        res = compute_partition_function([E0], temperature_K=T)
        Z_expected = math.exp(-E0 / kBT)
        assert abs(res.numerical_result - Z_expected) / Z_expected < 1e-10
        # mean_energy == E0 for single level
        assert abs(res.scalars["mean_energy_eV"] - E0) < 1e-10


# ---------------------------------------------------------------------------
# 7. estimate_pi_monte_carlo
# ---------------------------------------------------------------------------

class TestEstimatePiMonteCarlo:

    def test_returns_physics_result(self):
        res = estimate_pi_monte_carlo(n_samples=100_000, seed=42)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "estimate_pi_monte_carlo"

    def test_pi_within_5sigma(self):
        """n=1e6, seed=42: |pi_est - pi| < 5 * error_estimate (5-sigma bound)."""
        res = estimate_pi_monte_carlo(n_samples=1_000_000, seed=42)
        assert abs(res.numerical_result - math.pi) < 5 * res.error_estimate

    def test_error_estimate_small(self):
        """error_estimate < 0.01 for n=1e6."""
        res = estimate_pi_monte_carlo(n_samples=1_000_000, seed=42)
        assert res.error_estimate < 0.01

    def test_error_vs_analytical_set(self):
        res = estimate_pi_monte_carlo(n_samples=1_000_000, seed=42)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 0.01  # within 1% of true pi

    def test_convergence_arrays_shape(self):
        """n_samples_history and pi_estimate_history must have the same nonzero length."""
        res = estimate_pi_monte_carlo(n_samples=1_000_000, seed=42)
        n_hist = res.arrays["n_samples_history"]
        pi_hist = res.arrays["pi_estimate_history"]
        assert len(n_hist) == len(pi_hist)
        assert len(n_hist) > 0

    def test_convergence_arrays_log_checkpoints(self):
        """For n=1e6, checkpoints should include 1000, 10000, 100000, 1000000."""
        res = estimate_pi_monte_carlo(n_samples=1_000_000, seed=42)
        n_hist = res.arrays["n_samples_history"]
        assert 1000 in n_hist
        assert 1_000_000 in n_hist

    def test_convergence_improves_with_n(self):
        """Later checkpoints should be closer to pi on average (not guaranteed each step)."""
        res = estimate_pi_monte_carlo(n_samples=1_000_000, seed=42)
        pi_hist = np.array(res.arrays["pi_estimate_history"])
        # Last estimate should be closer to pi than first estimate
        err_first = abs(pi_hist[0] - math.pi)
        err_last = abs(pi_hist[-1] - math.pi)
        assert err_last < err_first

    def test_plot_exists(self):
        """PNG plot must be written to disk."""
        res = estimate_pi_monte_carlo(n_samples=100_000, seed=1)
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_seed_reproducibility(self):
        r1 = estimate_pi_monte_carlo(n_samples=10_000, seed=7)
        r2 = estimate_pi_monte_carlo(n_samples=10_000, seed=7)
        assert r1.numerical_result == r2.numerical_result

    def test_convergence_order_inv_sqrt_n(self):
        """Statistical error ∝ 1/sqrt(n): doubling n halves error_estimate."""
        r1 = estimate_pi_monte_carlo(n_samples=100_000, seed=0)
        r2 = estimate_pi_monte_carlo(n_samples=400_000, seed=0)
        ratio = r1.error_estimate / r2.error_estimate
        # Should be ~ sqrt(4) = 2 (allow generous margin)
        assert 1.5 < ratio < 3.0

    def test_analytical_value_is_pi(self):
        res = estimate_pi_monte_carlo(n_samples=10_000, seed=42)
        assert abs(res.analytical_value - math.pi) < 1e-14


# ---------------------------------------------------------------------------
# TOOL_REGISTRY integration
# ---------------------------------------------------------------------------

class TestToolRegistry:

    def test_all_integration_functions_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        expected = {
            "trapezoidal_rule",
            "simpsons_rule",
            "gaussian_quadrature",
            "monte_carlo_integration",
            "integrate_gaussian_probability",
            "compute_partition_function",
            "estimate_pi_monte_carlo",
        }
        for name in expected:
            assert name in TOOL_REGISTRY, f"{name!r} not in TOOL_REGISTRY"

    def test_registry_entries_have_required_fields(self):
        from physics_engine._registry import TOOL_REGISTRY
        required = ("name", "description", "equation", "category",
                    "parameters", "returns", "callable")
        integration_names = {
            "trapezoidal_rule", "simpsons_rule", "gaussian_quadrature",
            "monte_carlo_integration", "integrate_gaussian_probability",
            "compute_partition_function", "estimate_pi_monte_carlo",
        }
        for name in integration_names:
            entry = TOOL_REGISTRY[name]
            for field in required:
                assert field in entry, f"'{field}' missing from TOOL_REGISTRY['{name}']"

    def test_category_correct(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in (
            "trapezoidal_rule", "simpsons_rule", "gaussian_quadrature",
            "monte_carlo_integration", "integrate_gaussian_probability",
            "compute_partition_function", "estimate_pi_monte_carlo",
        ):
            assert TOOL_REGISTRY[name]["category"] == "numerical_methods/integration"

    def test_callables_are_callable(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in (
            "trapezoidal_rule", "simpsons_rule", "gaussian_quadrature",
            "monte_carlo_integration", "integrate_gaussian_probability",
            "compute_partition_function", "estimate_pi_monte_carlo",
        ):
            fn = TOOL_REGISTRY[name]["callable"]
            assert callable(fn), f"callable for '{name}' is not callable"
