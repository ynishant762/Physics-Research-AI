"""
Tests for physics_engine.numerical_methods.root_finding
========================================================

Each test carries an explicit tolerance comment explaining the expected accuracy.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from physics_engine.numerical_methods.root_finding import (
    bisection,
    newton_raphson,
    secant_method,
    false_position,
    find_kepler_eccentric_anomaly,
    find_quantum_well_energy,
    find_transcendental_root,
)
from physics_engine._types import PhysicsResult, ConvergenceInfo

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

SQRT2 = math.sqrt(2.0)


def _f_x2_minus2(x: float) -> float:
    """f(x) = x^2 - 2; root at sqrt(2) ≈ 1.41421356..."""
    return x * x - 2.0


def _df_x2_minus2(x: float) -> float:
    """f'(x) = 2x"""
    return 2.0 * x


def _f_x3_minus_x_minus2(x: float) -> float:
    """f(x) = x^3 - x - 2; root ≈ 1.5213797068045676"""
    return x ** 3 - x - 2.0


# ---------------------------------------------------------------------------
# 1. Bisection tests
# ---------------------------------------------------------------------------

class TestBisection:
    def test_root_of_x2_minus2(self):
        # Tolerance: bisection halves interval each step; after 50 iterations
        # the bracket is < 2^-50 ≈ 9e-16. With tol=1e-10 we expect |root-sqrt(2)| < 1e-10.
        result = bisection(_f_x2_minus2, 1.0, 2.0)
        assert isinstance(result, PhysicsResult)
        root = result.numerical_result
        assert abs(root - SQRT2) < 1e-10  # tol: bisection guarantees bracket width < tol

    def test_converged_true(self):
        result = bisection(_f_x2_minus2, 1.0, 2.0)
        assert result.convergence is not None
        assert result.convergence.converged is True

    def test_residual_history_length_matches_iterations(self):
        # The residual_history list must have exactly `iterations` entries,
        # one per bisection step performed.
        result = bisection(_f_x2_minus2, 1.0, 2.0)
        conv = result.convergence
        assert conv is not None
        assert len(conv.residual_history) == conv.iterations

    def test_midpoints_stored(self):
        result = bisection(_f_x2_minus2, 1.0, 2.0)
        assert "midpoints" in result.arrays
        assert len(result.arrays["midpoints"]) > 0

    def test_bracket_error_when_same_sign(self):
        # f(1)*f(3) = (1-2)*(9-2) = -7 < 0 is a valid bracket — use a bad one instead.
        # f(2)*f(3) = (4-2)*(9-2) = 14 > 0 — both positive, should raise ValueError.
        with pytest.raises(ValueError, match="Bisection requires"):
            bisection(_f_x2_minus2, 2.0, 3.0)

    def test_bracket_error_message(self):
        # f(-4) = 14 > 0, f(-3) = 7 > 0 => same sign, must raise ValueError
        with pytest.raises(ValueError):
            bisection(_f_x2_minus2, -4.0, -3.0)  # both positive f values (14 and 7)

    def test_negative_bracket(self):
        # Root at -sqrt(2) ≈ -1.41421; bracket [-2, -1]
        result = bisection(_f_x2_minus2, -2.0, -1.0)
        assert abs(result.numerical_result - (-SQRT2)) < 1e-10


# ---------------------------------------------------------------------------
# 2. Newton-Raphson tests
# ---------------------------------------------------------------------------

class TestNewtonRaphson:
    def test_root_of_x2_minus2_with_derivative(self):
        # Tolerance: Newton-Raphson has quadratic convergence; starting from x0=1.5
        # we expect |root - sqrt(2)| < 1e-10 in very few iterations.
        result = newton_raphson(_f_x2_minus2, _df_x2_minus2, x0=1.5)
        assert abs(result.numerical_result - SQRT2) < 1e-10

    def test_converged_true(self):
        result = newton_raphson(_f_x2_minus2, _df_x2_minus2, x0=1.5)
        assert result.convergence is not None
        assert result.convergence.converged is True

    def test_quadratic_convergence_fewer_than_10_iterations(self):
        # Quadratic convergence: Newton-Raphson on f(x)=x^2-2 from x0=1.5
        # should converge in < 10 iterations comfortably (typically 4-5).
        result = newton_raphson(_f_x2_minus2, _df_x2_minus2, x0=1.5)
        assert result.convergence.iterations < 10  # tol: quadratic convergence guarantee

    def test_finite_difference_approximation(self):
        # With df=None, central finite differences (h=1e-7) are used.
        # Should still achieve |root - sqrt(2)| < 1e-10.
        result = newton_raphson(_f_x2_minus2, df=None, x0=1.5)
        assert abs(result.numerical_result - SQRT2) < 1e-10

    def test_finite_diff_also_converges_quickly(self):
        result = newton_raphson(_f_x2_minus2, df=None, x0=1.5)
        assert result.convergence.converged is True
        assert result.convergence.iterations < 10  # tol: finite-diff Newton still quadratic

    def test_arrays_populated(self):
        result = newton_raphson(_f_x2_minus2, _df_x2_minus2, x0=1.5)
        assert "x_iterates" in result.arrays
        assert "residuals" in result.arrays
        assert len(result.arrays["x_iterates"]) > 1

    def test_x_iterates_starts_with_x0(self):
        result = newton_raphson(_f_x2_minus2, _df_x2_minus2, x0=1.5)
        assert abs(result.arrays["x_iterates"][0] - 1.5) < 1e-15


# ---------------------------------------------------------------------------
# 3. Secant Method tests
# ---------------------------------------------------------------------------

class TestSecantMethod:
    def test_root_of_x2_minus2(self):
        # Tolerance: Secant has superlinear convergence order ~1.618;
        # starting from x0=1.0, x1=2.0, expect |root - sqrt(2)| < 1e-10 in < 20 iterations.
        result = secant_method(_f_x2_minus2, x0=1.0, x1=2.0)
        assert abs(result.numerical_result - SQRT2) < 1e-10

    def test_converges_in_fewer_than_20_iterations(self):
        result = secant_method(_f_x2_minus2, x0=1.0, x1=2.0)
        assert result.convergence is not None
        assert result.convergence.iterations < 20  # tol: superlinear convergence

    def test_converged_flag_true(self):
        result = secant_method(_f_x2_minus2, x0=1.0, x1=2.0)
        assert result.convergence.converged is True

    def test_arrays_populated(self):
        result = secant_method(_f_x2_minus2, x0=1.0, x1=2.0)
        assert "x_iterates" in result.arrays
        assert len(result.arrays["x_iterates"]) >= 2


# ---------------------------------------------------------------------------
# 4. False Position tests
# ---------------------------------------------------------------------------

class TestFalsePosition:
    def test_root_of_x3_minus_x_minus2(self):
        # Root of x^3 - x - 2 is 1.5213797068045676...
        # Tolerance: with Illinois modification, convergence is robust;
        # expect |root - exact| < 1e-8 with default tol=1e-10.
        EXACT_ROOT = 1.5213797068045676
        result = false_position(_f_x3_minus_x_minus2, a=1.0, b=2.0)
        assert abs(result.numerical_result - EXACT_ROOT) < 1e-8  # tol: Illinois-modified regula falsi

    def test_converged_true(self):
        result = false_position(_f_x3_minus_x_minus2, a=1.0, b=2.0)
        assert result.convergence is not None
        assert result.convergence.converged is True

    def test_bracket_error_when_same_sign(self):
        with pytest.raises(ValueError, match="false_position requires"):
            false_position(_f_x3_minus_x_minus2, a=2.0, b=3.0)  # both positive

    def test_root_of_x2_minus2(self):
        # Additional check: same test function as bisection
        result = false_position(_f_x2_minus2, a=1.0, b=2.0)
        assert abs(result.numerical_result - SQRT2) < 1e-8


# ---------------------------------------------------------------------------
# 5. Kepler Eccentric Anomaly tests
# ---------------------------------------------------------------------------

class TestKeplerEccentricAnomaly:
    def test_M90_e05_known_value(self):
        # Known result: M=90° = pi/2 rad, e=0.5.
        # Solving E - 0.5*sin(E) = pi/2 gives E ≈ 2.0209799380897704 rad ≈ 115.7936...°
        # (verified by substitution: residual < 1e-15).
        # Tolerance: Newton's method should achieve |residual| < 1e-10,
        # so |E_deg - exact_deg| < 1e-6 degrees.
        result = find_kepler_eccentric_anomaly(M_deg=90.0, eccentricity=0.5, method="newton")
        assert isinstance(result, PhysicsResult)
        E_rad_exact = 2.0209799380897704  # computed by iterating to machine precision
        E_deg_exact = math.degrees(E_rad_exact)
        E_deg_computed = result.scalars["E_deg"]
        assert abs(E_deg_computed - E_deg_exact) < 1e-6  # tol: Newton converges to < 1e-10 rad

    def test_zero_eccentricity_gives_E_equals_M(self):
        # For circular orbit (e=0): Kepler's equation M = E - 0 => E = M exactly.
        # Tolerance: should be exact to machine precision, test with 1e-12.
        for M_val in [0.0, 45.0, 90.0, 180.0, 270.0]:
            result = find_kepler_eccentric_anomaly(M_deg=M_val, eccentricity=0.0, method="newton")
            assert abs(result.scalars["E_deg"] - M_val) < 1e-12  # tol: trivial case, exact

    def test_high_eccentricity_converges(self):
        # High eccentricity (e=0.99) is challenging; initial guess E0=pi is used.
        # Tolerance: verify convergence achieved and residual < 1e-9.
        result = find_kepler_eccentric_anomaly(M_deg=45.0, eccentricity=0.99, method="newton")
        assert result.convergence is not None
        assert result.convergence.converged is True
        assert result.convergence.final_residual < 1e-9  # tol: high-e case still converges

    def test_scalars_populated(self):
        result = find_kepler_eccentric_anomaly(M_deg=60.0, eccentricity=0.3)
        for key in ("E_deg", "true_anomaly_deg", "M_deg", "eccentricity"):
            assert key in result.scalars

    def test_plot_file_created(self):
        result = find_kepler_eccentric_anomaly(M_deg=90.0, eccentricity=0.5)
        assert result.plot_path is not None
        assert os.path.isfile(result.plot_path)

    def test_invalid_eccentricity_raises(self):
        with pytest.raises(ValueError):
            find_kepler_eccentric_anomaly(M_deg=90.0, eccentricity=1.0)

    def test_bisection_method_also_works(self):
        result = find_kepler_eccentric_anomaly(M_deg=90.0, eccentricity=0.5, method="bisection")
        assert result.convergence.converged is True
        E_rad_exact = 2.0209799380897704  # same reference as Newton test
        assert abs(result.scalars["E_deg"] - math.degrees(E_rad_exact)) < 1e-6

    def test_analytical_check_passes(self):
        # Verify |E - e*sin(E) - M| < 1e-12 at the solution (per spec).
        result = find_kepler_eccentric_anomaly(M_deg=120.0, eccentricity=0.6, method="newton")
        E_rad = math.radians(result.scalars["E_deg"])
        M_rad = math.radians(result.scalars["M_deg"])
        e = result.scalars["eccentricity"]
        residual = abs(E_rad - e * math.sin(E_rad) - M_rad)
        assert residual < 1e-12  # tol: spec requires analytic residual < 1e-12


# ---------------------------------------------------------------------------
# 6. Quantum Well Energy tests
# ---------------------------------------------------------------------------

class TestQuantumWellEnergy:
    def test_bound_state_energy_in_range(self):
        # For V0=10 eV, L=1 nm, electron mass (≈0.000549 amu), n=1:
        # Ground state energy must satisfy 0 < E < V0.
        # Using effective electron mass in amu: m_e = 9.10938e-31 kg / 1.66054e-27 kg/amu ≈ 5.486e-4 amu
        m_e_amu = 9.10938e-31 / 1.66053906660e-27  # ≈ 5.486e-4 amu
        result = find_quantum_well_energy(V0_eV=10.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        E = result.scalars["E_eV"]
        assert 0.0 < E < 10.0  # tol: fundamental bound-state constraint

    def test_finite_well_energy_below_infinite_well(self):
        # Finite-well energies are always LOWER than infinite-well energies
        # because the wavefunction penetrates into classically forbidden region.
        m_e_amu = 9.10938e-31 / 1.66053906660e-27
        result = find_quantum_well_energy(V0_eV=10.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        E_finite = result.scalars["E_eV"]
        E_infinite = result.scalars["E_infinite_well_eV"]
        assert E_finite < E_infinite  # tol: physics constraint, always holds

    def test_plot_file_exists(self):
        # The graphical solution plot must be saved to disk.
        m_e_amu = 9.10938e-31 / 1.66053906660e-27
        result = find_quantum_well_energy(V0_eV=10.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        assert result.plot_path is not None
        assert os.path.isfile(result.plot_path)

    def test_result_type(self):
        m_e_amu = 9.10938e-31 / 1.66053906660e-27
        result = find_quantum_well_energy(V0_eV=10.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        assert isinstance(result, PhysicsResult)

    def test_scalars_populated(self):
        m_e_amu = 9.10938e-31 / 1.66053906660e-27
        result = find_quantum_well_energy(V0_eV=10.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        assert "E_eV" in result.scalars
        assert "E_infinite_well_eV" in result.scalars
        assert "V0_eV" in result.scalars

    def test_deeper_well_higher_energy(self):
        # Deeper well => higher ground-state energy (more confining potential).
        m_e_amu = 9.10938e-31 / 1.66053906660e-27
        r10 = find_quantum_well_energy(V0_eV=10.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        r20 = find_quantum_well_energy(V0_eV=20.0, L_nm=1.0, mass_amu=m_e_amu, n=1)
        assert r20.scalars["E_eV"] > r10.scalars["E_eV"]  # tol: physics constraint


# ---------------------------------------------------------------------------
# 7. Transcendental Root Finder tests
# ---------------------------------------------------------------------------

class TestFindTranscendentalRoot:
    def test_x_equals_cosx_bisection(self):
        # The Dottie number: unique fixed point of cos(x), x* ≈ 0.7390851332151607
        # Tolerance: bisection with tol=1e-10 should achieve |root - exact| < 1e-9.
        EXACT = 0.7390851332151607
        result = find_transcendental_root(equation="x_equals_cosx", method="bisection")
        assert abs(result.scalars["root"] - EXACT) < 1e-9  # tol: bisection to 1e-10

    def test_x_equals_cosx_root_is_fixed_point(self):
        # Verify: root satisfies x = cos(x) to tight tolerance.
        result = find_transcendental_root(equation="x_equals_cosx", method="bisection")
        x = result.scalars["root"]
        assert abs(x - math.cos(x)) < 1e-9  # tol: definition of fixed point

    def test_xexp_equals_1_bisection(self):
        # Root of x*e^x = 1 is x* = 1/W(1) = W(1) where W is Lambert W.
        # Numerically: x* ≈ 0.5671432904097838
        # Tolerance: |root - exact| < 1e-9.
        EXACT = 0.5671432904097838
        result = find_transcendental_root(equation="xexp_equals_1", method="bisection")
        assert abs(result.scalars["root"] - EXACT) < 1e-9  # tol: bisection to 1e-10

    def test_xexp_equals_1_satisfies_equation(self):
        result = find_transcendental_root(equation="xexp_equals_1", method="bisection")
        x = result.scalars["root"]
        assert abs(x * math.exp(x) - 1.0) < 1e-9  # tol: residual at solution

    def test_x_equals_cosx_newton(self):
        EXACT = 0.7390851332151607
        result = find_transcendental_root(equation="x_equals_cosx", method="newton")
        assert abs(result.scalars["root"] - EXACT) < 1e-9

    def test_xexp_equals_1_newton(self):
        EXACT = 0.5671432904097838
        result = find_transcendental_root(equation="xexp_equals_1", method="newton")
        assert abs(result.scalars["root"] - EXACT) < 1e-9

    def test_bessel_j0_first_root(self):
        # First positive zero of J0(x) ≈ 2.4048255576957727
        # Tolerance: |root - exact| < 1e-8 (Bessel root is well-characterised).
        EXACT_J0_ROOT = 2.4048255576957727
        result = find_transcendental_root(equation="bessel_j0", method="bisection")
        assert abs(result.scalars["root"] - EXACT_J0_ROOT) < 1e-8  # tol: Bessel root

    def test_plot_file_created(self):
        result = find_transcendental_root(equation="x_equals_cosx", method="bisection")
        assert result.plot_path is not None
        assert os.path.isfile(result.plot_path)

    def test_residual_at_root_small(self):
        result = find_transcendental_root(equation="x_equals_cosx", method="bisection")
        assert result.scalars["residual_at_root"] < 1e-9  # tol: function value at root

    def test_invalid_equation_raises(self):
        with pytest.raises(ValueError, match="Unknown equation"):
            find_transcendental_root(equation="not_an_equation")

    def test_result_is_physics_result(self):
        result = find_transcendental_root(equation="x_equals_cosx")
        assert isinstance(result, PhysicsResult)

    def test_convergence_info_present(self):
        result = find_transcendental_root(equation="xexp_equals_1")
        assert result.convergence is not None
        assert result.convergence.converged is True
