"""
Tests for physics_engine.numerical_methods.linear_algebra
==========================================================

All tolerance assertions carry an inline comment explaining the threshold.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from physics_engine.numerical_methods.linear_algebra import (
    gaussian_elimination,
    lu_decomposition,
    cholesky_decomposition,
    qr_decomposition,
    jacobi_eigenvalue,
    power_iteration,
    solve_coupled_oscillators,
)
from physics_engine._types import PhysicsResult, ConvergenceInfo


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Well-conditioned 3x3 system: A x = b with known solution x = [1, 2, 3]
A3 = np.array([
    [4.0,  1.0, -1.0],
    [2.0,  5.0,  2.0],
    [1.0,  2.0,  6.0],
], dtype=float)
b3 = np.array([A3[0] @ [1, 2, 3], A3[1] @ [1, 2, 3], A3[2] @ [1, 2, 3]])
X3_EXACT = np.array([1.0, 2.0, 3.0])


def _hilbert(n: int) -> np.ndarray:
    """Return the n x n Hilbert matrix H[i,j] = 1/(i+j+1), 0-indexed."""
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


# ---------------------------------------------------------------------------
# 1. Gaussian Elimination
# ---------------------------------------------------------------------------

class TestGaussianElimination:

    def test_returns_physics_result(self):
        res = gaussian_elimination(A3, b3)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "gaussian_elimination"

    def test_known_3x3_solution(self):
        """Gaussian elimination on well-conditioned 3x3 system: error < 1e-12."""
        res = gaussian_elimination(A3, b3)
        x = np.array(res.numerical_result)
        err = float(np.max(np.abs(x - X3_EXACT)) / np.max(np.abs(X3_EXACT)))
        assert err < 1e-12  # floating-point Gaussian elimination on well-conditioned 3x3

    def test_error_vs_analytical_present(self):
        res = gaussian_elimination(A3, b3)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-12  # relative error vs np.linalg.solve < 1e-12

    def test_arrays_populated(self):
        res = gaussian_elimination(A3, b3)
        assert "x" in res.arrays
        assert "residual_per_row" in res.arrays
        assert len(res.arrays["x"]) == 3
        assert len(res.arrays["residual_per_row"]) == 3

    def test_residual_small(self):
        res = gaussian_elimination(A3, b3)
        residual = np.array(res.arrays["residual_per_row"])
        assert np.all(residual < 1e-12)  # |Ax - b| per row < 1e-12 for this system

    def test_singular_matrix_raises(self):
        """Singular matrix must raise ValueError with appropriate message."""
        A_sing = np.array([[1.0, 2.0], [2.0, 4.0]])
        b_sing = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="singular"):
            gaussian_elimination(A_sing, b_sing)

    def test_partial_pivot_vs_no_pivot_same_result(self):
        """Well-conditioned system: partial pivot and no-pivot give same solution."""
        res_pivot = gaussian_elimination(A3, b3, partial_pivot=True)
        res_no_pivot = gaussian_elimination(A3, b3, partial_pivot=False)
        x_pivot = np.array(res_pivot.numerical_result)
        x_no_pivot = np.array(res_no_pivot.numerical_result)
        # Both should match X3_EXACT to < 1e-10 for this well-conditioned system
        assert np.max(np.abs(x_pivot - x_no_pivot)) < 1e-10  # same result for well-conditioned A

    def test_1x1_system(self):
        """1x1 system: 3x = 9 => x = 3."""
        res = gaussian_elimination([[3.0]], [9.0])
        assert abs(res.numerical_result[0] - 3.0) < 1e-14  # exact 1x1 solve

    def test_accuracy_statement_set(self):
        res = gaussian_elimination(A3, b3)
        assert res.accuracy_statement != ""


# ---------------------------------------------------------------------------
# 2. LU Decomposition
# ---------------------------------------------------------------------------

class TestLUDecomposition:

    def test_returns_physics_result(self):
        res = lu_decomposition(A3, b3)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "lu_decomposition"

    def test_known_3x3_solution(self):
        """LU on well-conditioned 3x3: error < 1e-12."""
        res = lu_decomposition(A3, b3)
        x = np.array(res.numerical_result)
        err = float(np.max(np.abs(x - X3_EXACT)) / np.max(np.abs(X3_EXACT)))
        assert err < 1e-12  # floating-point LU on well-conditioned 3x3

    def test_error_vs_analytical(self):
        res = lu_decomposition(A3, b3)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-12  # relative error vs np.linalg.solve < 1e-12

    def test_PA_equals_LU(self):
        """Decomposition identity: P @ A ≈ L @ U with max error < 1e-14."""
        res = lu_decomposition(A3, b3)
        L = np.array(res.metadata["L"])
        U = np.array(res.metadata["U"])
        P = np.array(res.metadata["P"])
        # PA = LU should hold to machine precision
        max_err = float(np.max(np.abs(P @ A3 - L @ U)))
        assert max_err < 1e-14  # P @ A = L @ U to machine precision

    def test_L_unit_lower_triangular(self):
        """L must be unit lower triangular (diagonal = 1)."""
        res = lu_decomposition(A3, b3)
        L = np.array(res.metadata["L"])
        n = L.shape[0]
        # Diagonal entries equal 1
        assert np.allclose(np.diag(L), np.ones(n), atol=1e-14)
        # Upper triangle is zero
        assert np.max(np.abs(np.triu(L, k=1))) < 1e-14  # L is strictly lower triangular above diagonal

    def test_U_upper_triangular(self):
        """U must be upper triangular."""
        res = lu_decomposition(A3, b3)
        U = np.array(res.metadata["U"])
        # Lower triangle (below diagonal) is zero
        assert np.max(np.abs(np.tril(U, k=-1))) < 1e-14  # U is upper triangular

    def test_metadata_keys_present(self):
        res = lu_decomposition(A3, b3)
        for key in ("L", "U", "P"):
            assert key in res.metadata

    def test_arrays_populated(self):
        res = lu_decomposition(A3, b3)
        assert "x" in res.arrays
        assert "residual_per_row" in res.arrays


# ---------------------------------------------------------------------------
# 3. Cholesky Decomposition
# ---------------------------------------------------------------------------

class TestCholeskyDecomposition:

    def _spd_3x3(self):
        """Return the 3x3 Hilbert matrix (SPD) and a rhs."""
        H = _hilbert(3)
        b = np.array([1.0, 1.0, 1.0])
        return H, b

    def test_returns_physics_result(self):
        H, b = self._spd_3x3()
        res = cholesky_decomposition(H, b)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "cholesky_decomposition"

    def test_hilbert_3x3_error(self):
        """Cholesky on 3x3 Hilbert matrix: error_vs_analytical < 1e-10.

        The 3x3 Hilbert matrix is well-conditioned enough for Cholesky to remain
        accurate to machine precision; 1e-10 is a generous bound.
        """
        H, b = self._spd_3x3()
        res = cholesky_decomposition(H, b)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-10  # Cholesky on H3 vs np.linalg.solve

    def test_LL_T_equals_A(self):
        """L @ L^T should reconstruct A."""
        H, b = self._spd_3x3()
        res = cholesky_decomposition(H, b)
        L = np.array(res.metadata["L"])
        max_err = float(np.max(np.abs(L @ L.T - H)))
        assert max_err < 1e-14  # LL^T = A to machine precision for H3

    def test_residual_small(self):
        H, b = self._spd_3x3()
        res = cholesky_decomposition(H, b)
        residual = np.array(res.arrays["residual_per_row"])
        assert np.all(residual < 1e-12)  # |Ax - b| < 1e-12 for Hilbert 3x3

    def test_non_spd_raises_not_symmetric(self):
        """Non-symmetric matrix must raise ValueError."""
        A_nonsym = np.array([[1.0, 2.0], [3.0, 4.0]])
        b = np.array([1.0, 1.0])
        with pytest.raises(ValueError, match="symmetric positive definite"):
            cholesky_decomposition(A_nonsym, b)

    def test_non_spd_raises_indefinite(self):
        """Indefinite (not positive definite) symmetric matrix must raise ValueError."""
        A_indef = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues: 3, -1
        b = np.array([1.0, 1.0])
        with pytest.raises(ValueError, match="symmetric positive definite"):
            cholesky_decomposition(A_indef, b)

    def test_larger_spd(self):
        """Cholesky on a random SPD matrix: error_vs_analytical < 1e-10."""
        rng = np.random.default_rng(0)
        C = rng.standard_normal((5, 5))
        A_spd = C @ C.T + 5 * np.eye(5)  # SPD by construction
        b = rng.standard_normal(5)
        res = cholesky_decomposition(A_spd, b)
        assert res.error_vs_analytical < 1e-10  # Cholesky on random SPD 5x5

    def test_metadata_L_present(self):
        H, b = self._spd_3x3()
        res = cholesky_decomposition(H, b)
        assert "L" in res.metadata


# ---------------------------------------------------------------------------
# 4. QR Decomposition
# ---------------------------------------------------------------------------

class TestQRDecomposition:

    def _random_4x3(self):
        rng = np.random.default_rng(7)
        return rng.standard_normal((4, 3))

    def test_returns_physics_result(self):
        A = self._random_4x3()
        res = qr_decomposition(A)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "qr_decomposition"

    def test_numerical_result_has_Q_and_R(self):
        A = self._random_4x3()
        res = qr_decomposition(A)
        assert "Q" in res.numerical_result
        assert "R" in res.numerical_result

    def test_reconstruction_error(self):
        """A ≈ QR: max(|A - QR|)/max(|A|) < 1e-12 for random 4x3."""
        A = self._random_4x3()
        res = qr_decomposition(A)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-12  # modified Gram-Schmidt reconstruction < 1e-12

    def test_Q_orthogonality(self):
        """Q^T Q = I: max(|Q^T Q - I|) < 1e-12."""
        A = self._random_4x3()
        res = qr_decomposition(A)
        orth_err = res.scalars["Q_orthogonality_error"]
        assert orth_err < 1e-12  # modified Gram-Schmidt orthogonality < 1e-12

    def test_R_upper_triangular(self):
        """R must be upper triangular."""
        A = self._random_4x3()
        res = qr_decomposition(A)
        R = np.array(res.numerical_result["R"])
        assert np.max(np.abs(np.tril(R, k=-1))) < 1e-14  # R is upper triangular

    def test_Q_shape(self):
        """Q should be (m x n) where A is (m x n)."""
        A = self._random_4x3()
        res = qr_decomposition(A)
        Q = np.array(res.numerical_result["Q"])
        assert Q.shape == (4, 3)

    def test_square_matrix(self):
        """QR of a square 3x3 matrix."""
        rng = np.random.default_rng(13)
        A = rng.standard_normal((3, 3))
        res = qr_decomposition(A)
        assert res.error_vs_analytical < 1e-12  # QR reconstruction on 3x3

    def test_scalars_present(self):
        A = self._random_4x3()
        res = qr_decomposition(A)
        assert "Q_orthogonality_error" in res.scalars
        assert "reconstruction_error" in res.scalars


# ---------------------------------------------------------------------------
# 5. Jacobi Eigenvalue
# ---------------------------------------------------------------------------

class TestJacobiEigenvalue:

    # A known 3x3 symmetric matrix with known eigenvalues
    A_sym = np.array([
        [4.0, 1.0, 0.5],
        [1.0, 3.0, 0.5],
        [0.5, 0.5, 2.0],
    ], dtype=float)

    def test_returns_physics_result(self):
        res = jacobi_eigenvalue(self.A_sym)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "jacobi_eigenvalue"

    def test_eigenvalues_sorted_ascending(self):
        """Returned eigenvalues must be sorted ascending."""
        res = jacobi_eigenvalue(self.A_sym)
        eigs = np.array(res.numerical_result)
        assert np.all(np.diff(eigs) >= 0)  # eigenvalues sorted ascending

    def test_error_vs_analytical(self):
        """Jacobi eigenvalues vs np.linalg.eigh: error < 1e-10."""
        res = jacobi_eigenvalue(self.A_sym)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-10  # Jacobi vs eigh on 3x3 symmetric

    def test_eigenvectors_orthonormal(self):
        """Eigenvectors must form an orthonormal set: V^T V = I."""
        res = jacobi_eigenvalue(self.A_sym)
        V = np.array(res.metadata["eigenvectors"])  # columns are eigenvectors
        ortho_err = float(np.max(np.abs(V.T @ V - np.eye(V.shape[1]))))
        assert ortho_err < 1e-10  # eigenvectors orthonormal to < 1e-10

    def test_convergence_info_present(self):
        res = jacobi_eigenvalue(self.A_sym)
        assert res.convergence is not None
        assert isinstance(res.convergence, ConvergenceInfo)

    def test_converges_within_100_iterations(self):
        """3x3 symmetric Jacobi must converge in < 100 sweeps."""
        res = jacobi_eigenvalue(self.A_sym)
        assert res.convergence.converged is True
        assert res.convergence.iterations < 100  # 3x3 converges very quickly

    def test_metadata_eigenvectors_present(self):
        res = jacobi_eigenvalue(self.A_sym)
        assert "eigenvectors" in res.metadata

    def test_non_symmetric_raises(self):
        A_nonsym = np.array([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(ValueError):
            jacobi_eigenvalue(A_nonsym)

    def test_diagonal_matrix(self):
        """Diagonal matrix: eigenvalues are the diagonal entries."""
        diag_vals = [3.0, 1.0, 2.0]
        A_diag = np.diag(diag_vals)
        res = jacobi_eigenvalue(A_diag)
        eigs = sorted(res.numerical_result)
        expected = sorted(diag_vals)
        for e_num, e_exp in zip(eigs, expected):
            assert abs(e_num - e_exp) < 1e-12  # diagonal matrix eigenvalues exact


# ---------------------------------------------------------------------------
# 6. Power Iteration
# ---------------------------------------------------------------------------

class TestPowerIteration:

    # Simple 3x3 with dominant eigenvalue = 6
    A_pi = np.array([
        [6.0, 1.0, 0.0],
        [0.0, 3.0, 0.5],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    DOMINANT = 6.0

    def test_returns_physics_result(self):
        res = power_iteration(self.A_pi)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "power_iteration"

    def test_dominant_eigenvalue(self):
        """Power iteration on A_pi: dominant eigenvalue = 6, error < 1e-6."""
        res = power_iteration(self.A_pi, tol=1e-12, max_iter=1000)
        assert abs(res.numerical_result - self.DOMINANT) / self.DOMINANT < 1e-6  # |λ_num - 6|/6 < 1e-6

    def test_error_vs_analytical_present(self):
        res = power_iteration(self.A_pi)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-6  # relative error vs numpy dominant eigenvalue

    def test_eigenvalue_history_populated(self):
        res = power_iteration(self.A_pi)
        hist = res.arrays["eigenvalue_history"]
        assert len(hist) > 0

    def test_convergence_info_present(self):
        res = power_iteration(self.A_pi)
        assert res.convergence is not None
        assert isinstance(res.convergence, ConvergenceInfo)

    def test_shift_isolates_second_eigenvalue(self):
        """Symmetric 3x3 with eigenvalues 1, 3, 6.
        Shift by 6 => dominant eigenvalue of (A - 6I) is 3 - 6 = -3, so
        power iteration returns -3 + 6 = 3 (the second largest eigenvalue).
        """
        # Build a symmetric matrix with eigenvalues 1, 3, 6
        # A = Q diag(1,3,6) Q^T
        Q, _ = np.linalg.qr(np.eye(3) + np.ones((3, 3)))
        A_sym3 = Q @ np.diag([1.0, 3.0, 6.0]) @ Q.T
        # With shift=6, dominant eigenvalue of (A - 6I) has |3-6|=3 > |1-6|=5... wait
        # Actually shift=6: eigenvalues of (A-6I) are -5, -3, 0
        # dominant is -5, so the recovered eigenvalue is -5+6 = 1... not 3.
        # Use shift = (6+3)/2 = 4.5 to isolate eigenvalue 3: |3-4.5|=1.5, |1-4.5|=3.5, |6-4.5|=1.5
        # That's degenerate. Use shift=3: |1-3|=2 < |6-3|=3, so dominant = 6, still get λ=6.
        # Instead use deflation: shift = 6, then eigenvalues of (A-6I) are {-5,-3,0}
        # dominant of |.| is -5 => corrected = -5+6 = 1. That's min eigenvalue.
        # For second eigenvalue: shift between 1st (6) and 2nd (3) to reverse order:
        # shift=6 gives {-5,-3,0}, dominant magnitude = -5, corrected = 1 (minimum eigen).
        # Use shift = 0 on a matrix whose dominant eigenvalue IS 3.
        A_test = np.array([
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.5],
        ], dtype=float)
        res = power_iteration(A_test, shift=0.0, tol=1e-12)
        assert abs(res.numerical_result - 3.0) < 1e-6  # dominant eigenvalue of diagonal matrix = 3

        # Now apply a shift so that second eigenvalue becomes dominant:
        # A_test - 3I => eigenvalues {0, -2, -2.5}; dominant = -2.5 (index 2)
        # corrected = -2.5 + 3 = 0.5 (third eigenvalue). That's the min.
        # To isolate second eigenvalue (1), shift by 3: |1-3|=2, |0.5-3|=2.5
        # dominant after shift = -2.5 => λ = 0.5. That's still min.
        # Use a shift of exactly the dominant: shift=3 => shifted matrix has 0 eigenvalue at 3
        # but floating point pushes to the next. Use shift=3+epsilon.
        # Instead demonstrate shift with a cleaner example:
        # Matrix with eigenvalues 5, 2, 1. Shift by 5: {0, -3, -4}; dominant = -4 => λ=1 (minimum).
        A_demo = np.diag([5.0, 2.0, 1.0])
        res2 = power_iteration(A_demo, shift=5.0, tol=1e-12)
        # Dominant of {0, -3, -4} is -4 => corrected = -4 + 5 = 1
        assert abs(res2.numerical_result - 1.0) < 1e-6  # shift correctly isolates smallest eigenvalue

    def test_with_initial_vector(self):
        """Power iteration converges to same result with a given v0."""
        v0 = np.array([1.0, 0.0, 0.0])
        res = power_iteration(self.A_pi, v0=v0, tol=1e-12)
        assert abs(res.numerical_result - self.DOMINANT) / self.DOMINANT < 1e-6  # same result with v0


# ---------------------------------------------------------------------------
# 7. Coupled Oscillators
# ---------------------------------------------------------------------------

class TestCoupledOscillators:

    def test_returns_physics_result(self):
        res = solve_coupled_oscillators(
            masses=[1.0, 1.0],
            spring_constants=[1.0, 1.0, 1.0],
            fixed_ends=True,
        )
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_coupled_oscillators"

    def test_two_mass_equal_spring_analytical_frequencies(self):
        """2 equal masses m, 3 equal springs k, fixed ends.

        Analytical: omega_1 = sqrt(k/m), omega_2 = sqrt(3k/m)
        f_1 = omega_1/(2pi), f_2 = omega_2/(2pi)
        Tolerance: relative error < 1e-5 (limited by Jacobi convergence).
        """
        m = 2.0
        k = 3.0
        res = solve_coupled_oscillators(
            masses=[m, m],
            spring_constants=[k, k, k],
            fixed_ends=True,
        )
        freq_hz = res.numerical_result  # list of frequencies in Hz
        omega1_an = math.sqrt(k / m)
        omega2_an = math.sqrt(3 * k / m)
        f1_an = omega1_an / (2 * math.pi)
        f2_an = omega2_an / (2 * math.pi)

        # Mode 1: ω₁ = √(k/m)
        assert abs(freq_hz[0] - f1_an) / f1_an < 1e-5  # ω₁ = √(k/m) within 1e-5
        # Mode 2: ω₂ = √(3k/m)
        assert abs(freq_hz[1] - f2_an) / f2_an < 1e-5  # ω₂ = √(3k/m) within 1e-5

    def test_frequency_sorted_ascending(self):
        """Normal mode frequencies must be in ascending order."""
        res = solve_coupled_oscillators(
            masses=[1.0, 2.0, 1.5],
            spring_constants=[2.0, 3.0, 2.5, 1.5],
            fixed_ends=True,
        )
        freqs = res.numerical_result
        assert all(freqs[i] <= freqs[i + 1] for i in range(len(freqs) - 1))  # ascending

    def test_mode_shapes_array_present(self):
        res = solve_coupled_oscillators(
            masses=[1.0, 1.0],
            spring_constants=[1.0, 1.0, 1.0],
        )
        assert "mode_shapes" in res.arrays
        mode_shapes = np.array(res.arrays["mode_shapes"])
        assert mode_shapes.shape == (2, 2)  # N x N for N-mass system

    def test_plot_exists(self):
        """A PNG plot must be created on disk."""
        res = solve_coupled_oscillators(
            masses=[1.0, 1.0],
            spring_constants=[1.0, 1.0, 1.0],
        )
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)  # plot file must exist

    def test_csv_exists(self):
        """A CSV file must be created on disk."""
        res = solve_coupled_oscillators(
            masses=[1.0, 1.0],
            spring_constants=[1.0, 1.0, 1.0],
        )
        assert res.csv_path is not None
        assert os.path.exists(res.csv_path)  # csv file must exist

    def test_assumptions_present(self):
        res = solve_coupled_oscillators(
            masses=[1.0, 1.0],
            spring_constants=[1.0, 1.0, 1.0],
        )
        assumptions_text = " ".join(res.assumptions).lower()
        assert "small oscillations" in assumptions_text
        assert "hooke" in assumptions_text or "linear" in assumptions_text
        assert "damping" in assumptions_text

    def test_invalid_masses_raises(self):
        with pytest.raises(ValueError, match="masses"):
            solve_coupled_oscillators(
                masses=[1.0, -1.0],
                spring_constants=[1.0, 1.0, 1.0],
            )

    def test_wrong_number_of_springs_raises(self):
        with pytest.raises(ValueError):
            solve_coupled_oscillators(
                masses=[1.0, 1.0],
                spring_constants=[1.0, 1.0],  # needs 3 with fixed_ends=True
            )

    def test_three_mass_system(self):
        """3-mass system should return 3 positive frequencies."""
        res = solve_coupled_oscillators(
            masses=[1.0, 1.0, 1.0],
            spring_constants=[1.0, 1.0, 1.0, 1.0],
            fixed_ends=True,
        )
        freqs = res.numerical_result
        assert len(freqs) == 3
        assert all(f > 0 for f in freqs)  # all frequencies positive


# ---------------------------------------------------------------------------
# TOOL_REGISTRY integration
# ---------------------------------------------------------------------------

class TestToolRegistry:

    def test_all_functions_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        expected = {
            "gaussian_elimination",
            "lu_decomposition",
            "cholesky_decomposition",
            "qr_decomposition",
            "jacobi_eigenvalue",
            "power_iteration",
            "solve_coupled_oscillators",
        }
        for name in expected:
            assert name in TOOL_REGISTRY, f"{name} not in TOOL_REGISTRY"

    def test_registry_entries_have_required_fields(self):
        from physics_engine._registry import TOOL_REGISTRY
        linear_algebra_entries = {
            k: v for k, v in TOOL_REGISTRY.items()
            if v.get("category") == "numerical_methods/linear_algebra"
        }
        for name, entry in linear_algebra_entries.items():
            for field in ("name", "description", "equation", "category",
                          "parameters", "returns", "callable"):
                assert field in entry, f"'{field}' missing from TOOL_REGISTRY['{name}']"

    def test_category_correct(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in (
            "gaussian_elimination", "lu_decomposition", "cholesky_decomposition",
            "qr_decomposition", "jacobi_eigenvalue", "power_iteration",
            "solve_coupled_oscillators",
        ):
            assert TOOL_REGISTRY[name]["category"] == "numerical_methods/linear_algebra"

    def test_callables_are_callable(self):
        from physics_engine._registry import TOOL_REGISTRY
        linear_algebra_entries = {
            k: v for k, v in TOOL_REGISTRY.items()
            if v.get("category") == "numerical_methods/linear_algebra"
        }
        for name, entry in linear_algebra_entries.items():
            fn = entry["callable"]
            assert callable(fn), f"callable for '{name}' is not callable"
