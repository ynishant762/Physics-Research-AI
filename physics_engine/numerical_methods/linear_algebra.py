"""
Linear Algebra Solvers — physics_engine.numerical_methods.linear_algebra
=========================================================================

Linear system solvers (all return PhysicsResult):
    gaussian_elimination, lu_decomposition, cholesky_decomposition, qr_decomposition

Eigenvalue methods:
    jacobi_eigenvalue, power_iteration

Physics application wrapper:
    solve_coupled_oscillators
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics_engine._types import PhysicsResult, ConvergenceInfo
from physics_engine._plotting import save_figure, save_csv, styled_figure
from physics_engine._registry import register


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_float_array(M) -> np.ndarray:
    return np.asarray(M, dtype=float)


def _rel_error_scalar(numerical: float, exact: float) -> float:
    """Relative error |num - exact| / |exact|; falls back to absolute if exact==0."""
    denom = abs(exact)
    if denom == 0.0:
        return abs(numerical)
    return abs(numerical - exact) / denom


def _rel_error_vec(numerical: np.ndarray, exact: np.ndarray) -> float:
    """max |num - exact| / max |exact|"""
    denom = float(np.max(np.abs(exact)))
    if denom == 0.0:
        return float(np.max(np.abs(numerical)))
    return float(np.max(np.abs(numerical - exact)) / denom)


# ---------------------------------------------------------------------------
# 1. Gaussian Elimination
# ---------------------------------------------------------------------------

def gaussian_elimination(
    A,
    b,
    partial_pivot: bool = True,
) -> PhysicsResult:
    r"""Solve A x = b via augmented-matrix row reduction with optional partial pivoting.

    Parameters
    ----------
    A : array_like, shape (n, n)
        Coefficient matrix.
    b : array_like, shape (n,)
        Right-hand side vector.
    partial_pivot : bool
        If True (default) apply partial pivoting for numerical stability.

    Returns
    -------
    PhysicsResult
        numerical_result: solution vector x as a list.
        arrays["x"]: solution vector.
        arrays["residual_per_row"]: |Ax - b| element-wise.
        error_vs_analytical: max relative deviation from np.linalg.solve.
    """
    A = _to_float_array(A)
    b = _to_float_array(b).ravel()
    n = len(b)
    if A.shape != (n, n):
        raise ValueError(f"A must be ({n},{n}), got {A.shape}")

    # Build augmented matrix [A | b]
    aug = np.hstack([A.copy(), b.reshape(-1, 1)])

    # Forward elimination
    for col in range(n):
        if partial_pivot:
            # Find row with largest absolute value in this column
            max_row = col + int(np.argmax(np.abs(aug[col:, col])))
            if max_row != col:
                aug[[col, max_row]] = aug[[max_row, col]]

        pivot = aug[col, col]
        if abs(pivot) < 1e-15:
            raise ValueError("Matrix is singular or nearly singular")

        for row in range(col + 1, n):
            factor = aug[row, col] / pivot
            aug[row, col:] -= factor * aug[col, col:]

    # Back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if abs(aug[i, i]) < 1e-15:
            raise ValueError("Matrix is singular or nearly singular")
        x[i] = (aug[i, n] - np.dot(aug[i, i + 1:n], x[i + 1:n])) / aug[i, i]

    # Validation
    x_numpy = np.linalg.solve(A, b)
    err = _rel_error_vec(x, x_numpy)
    residual = np.abs(A @ x - b)

    result = PhysicsResult(
        function_name="gaussian_elimination",
        equation_latex=r"A\mathbf{x} = \mathbf{b}",
        parameters={
            "A": A.tolist(),
            "b": b.tolist(),
            "partial_pivot": partial_pivot,
        },
        numerical_result=x.tolist(),
        arrays={
            "x": x.tolist(),
            "residual_per_row": residual.tolist(),
        },
        scalars={"max_residual": float(np.max(residual))},
        units={},
        error_vs_analytical=err,
        metadata={"method": "Gaussian elimination" + (" (partial pivot)" if partial_pivot else "")},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 2. LU Decomposition (Doolittle with partial pivoting)
# ---------------------------------------------------------------------------

def lu_decomposition(A, b) -> PhysicsResult:
    r"""Solve A x = b via Doolittle LU with partial pivoting (from scratch).

    Decomposes PA = LU, solves Ly = Pb, then Ux = y.

    Parameters
    ----------
    A : array_like, shape (n, n)
    b : array_like, shape (n,)

    Returns
    -------
    PhysicsResult
        numerical_result: solution vector x.
        metadata["L"], ["U"], ["P"]: decomposition factors as lists.
        error_vs_analytical: vs np.linalg.solve.
    """
    A = _to_float_array(A)
    b = _to_float_array(b).ravel()
    n = len(b)
    if A.shape != (n, n):
        raise ValueError(f"A must be ({n},{n}), got {A.shape}")

    # Work on a copy; build L, U in-place (Doolittle)
    U = A.copy()
    L = np.eye(n)
    P = np.eye(n)  # permutation matrix

    for col in range(n):
        # Partial pivot
        max_row = col + int(np.argmax(np.abs(U[col:, col])))
        if max_row != col:
            U[[col, max_row]] = U[[max_row, col]]
            P[[col, max_row]] = P[[max_row, col]]
            # Swap the already-computed part of L
            if col > 0:
                L[[col, max_row], :col] = L[[max_row, col], :col]

        pivot = U[col, col]
        if abs(pivot) < 1e-15:
            raise ValueError("Matrix is singular or nearly singular")

        for row in range(col + 1, n):
            factor = U[row, col] / pivot
            L[row, col] = factor
            U[row, col:] -= factor * U[col, col:]

    # Solve Ly = Pb (forward substitution)
    Pb = P @ b
    y = np.zeros(n)
    for i in range(n):
        y[i] = Pb[i] - np.dot(L[i, :i], y[:i])

    # Solve Ux = y (back substitution)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:n], x[i + 1:n])) / U[i, i]

    # Validation
    x_numpy = np.linalg.solve(A, b)
    err = _rel_error_vec(x, x_numpy)
    residual = np.abs(A @ x - b)

    result = PhysicsResult(
        function_name="lu_decomposition",
        equation_latex=r"PA = LU,\quad L\mathbf{y}=P\mathbf{b},\quad U\mathbf{x}=\mathbf{y}",
        parameters={"A": A.tolist(), "b": b.tolist()},
        numerical_result=x.tolist(),
        arrays={
            "x": x.tolist(),
            "residual_per_row": residual.tolist(),
        },
        scalars={"max_residual": float(np.max(residual))},
        units={},
        error_vs_analytical=err,
        metadata={
            "L": L.tolist(),
            "U": U.tolist(),
            "P": P.tolist(),
            "method": "Doolittle LU (partial pivot)",
        },
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 3. Cholesky Decomposition
# ---------------------------------------------------------------------------

def cholesky_decomposition(A, b) -> PhysicsResult:
    r"""Solve A x = b for symmetric positive-definite A via Cholesky A = LL^T.

    Parameters
    ----------
    A : array_like, shape (n, n) — must be symmetric positive definite.
    b : array_like, shape (n,)

    Returns
    -------
    PhysicsResult
        numerical_result: solution vector x.
        metadata["L"]: Cholesky factor.
        error_vs_analytical: vs np.linalg.solve.

    Raises
    ------
    ValueError
        If A is not symmetric positive definite.
    """
    A = _to_float_array(A)
    b = _to_float_array(b).ravel()
    n = len(b)
    if A.shape != (n, n):
        raise ValueError(f"A must be ({n},{n}), got {A.shape}")

    # Symmetry check
    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("Matrix must be symmetric positive definite")

    # Cholesky factorisation (Crout / standard algorithm)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                val = A[i, i] - s
                if val <= 0.0:
                    raise ValueError("Matrix must be symmetric positive definite")
                L[i, j] = math.sqrt(val)
            else:
                if abs(L[j, j]) < 1e-15:
                    raise ValueError("Matrix must be symmetric positive definite")
                L[i, j] = (A[i, j] - s) / L[j, j]

    # Forward substitution: Ly = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    # Back substitution: L^T x = y
    LT = L.T
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(LT[i, i + 1:], x[i + 1:])) / LT[i, i]

    # Validation
    x_numpy = np.linalg.solve(A, b)
    err = _rel_error_vec(x, x_numpy)
    residual = np.abs(A @ x - b)

    result = PhysicsResult(
        function_name="cholesky_decomposition",
        equation_latex=r"A = LL^T,\quad L\mathbf{y}=\mathbf{b},\quad L^T\mathbf{x}=\mathbf{y}",
        parameters={"A": A.tolist(), "b": b.tolist()},
        numerical_result=x.tolist(),
        arrays={
            "x": x.tolist(),
            "residual_per_row": residual.tolist(),
        },
        scalars={"max_residual": float(np.max(residual))},
        units={},
        error_vs_analytical=err,
        metadata={
            "L": L.tolist(),
            "method": "Cholesky (Crout)",
        },
        assumptions=["Matrix is symmetric positive definite"],
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 4. QR Decomposition (Modified Gram-Schmidt)
# ---------------------------------------------------------------------------

def qr_decomposition(A) -> PhysicsResult:
    r"""QR decomposition via modified Gram-Schmidt (from scratch).

    Parameters
    ----------
    A : array_like, shape (m, n), m >= n

    Returns
    -------
    PhysicsResult
        numerical_result: {"Q": ..., "R": ...}
        error_vs_analytical: max(|A - Q@R|) / max(|A|)
        scalars["Q_orthogonality_error"]: max(|Q^T Q - I|)
    """
    A = _to_float_array(A)
    m, n = A.shape
    if m < n:
        raise ValueError("A must have at least as many rows as columns (m >= n)")

    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.copy()

    for j in range(n):
        # Modified Gram-Schmidt: orthogonalise against already-computed columns
        for i in range(j):
            R[i, j] = float(np.dot(Q[:, i], V[:, j]))
            V[:, j] -= R[i, j] * Q[:, i]
        R[j, j] = float(np.linalg.norm(V[:, j]))
        if abs(R[j, j]) < 1e-15:
            raise ValueError("A does not have full column rank")
        Q[:, j] = V[:, j] / R[j, j]

    # Error metrics
    reconstruction_err_abs = np.max(np.abs(A - Q @ R))
    A_scale = float(np.max(np.abs(A)))
    reconstruction_err = reconstruction_err_abs / A_scale if A_scale > 0 else reconstruction_err_abs

    ortho_err = float(np.max(np.abs(Q.T @ Q - np.eye(n))))

    result = PhysicsResult(
        function_name="qr_decomposition",
        equation_latex=r"A = QR",
        parameters={"A": A.tolist()},
        numerical_result={"Q": Q.tolist(), "R": R.tolist()},
        arrays={},
        scalars={
            "Q_orthogonality_error": ortho_err,
            "reconstruction_error": reconstruction_err,
        },
        units={},
        error_vs_analytical=reconstruction_err,
        metadata={"method": "Modified Gram-Schmidt QR"},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 5. Jacobi Eigenvalue Method
# ---------------------------------------------------------------------------

def jacobi_eigenvalue(
    A,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> PhysicsResult:
    r"""Find all eigenvalues/vectors of a symmetric matrix via classical Jacobi rotations.

    Parameters
    ----------
    A : array_like, shape (n, n) — must be symmetric.
    tol : float
        Convergence tolerance on off-diagonal Frobenius norm.
    max_iter : int
        Maximum number of sweeps (each sweep processes all off-diagonal pairs).

    Returns
    -------
    PhysicsResult
        numerical_result: eigenvalues (sorted ascending) as a list.
        metadata["eigenvectors"]: corresponding eigenvectors as list of lists.
        error_vs_analytical: max deviation from np.linalg.eigh eigenvalues.
        convergence: ConvergenceInfo.
    """
    A = _to_float_array(A)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("A must be square")
    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("Jacobi eigenvalue method requires a symmetric matrix")

    D = A.copy()          # Will become diagonal with eigenvalues
    V = np.eye(n)         # Accumulates eigenvectors

    residual_history: list[float] = []

    def _off_diag_frobenius(M: np.ndarray) -> float:
        """Frobenius norm of the off-diagonal part."""
        off = M.copy()
        np.fill_diagonal(off, 0.0)
        return float(np.linalg.norm(off, "fro"))

    sweep = 0
    final_residual = _off_diag_frobenius(D)
    residual_history.append(final_residual)

    for sweep in range(1, max_iter + 1):
        # One sweep: find the largest |off-diagonal| element and apply Givens rotation
        # For classical Jacobi we rotate the single largest off-diagonal element per step.
        # Find indices (p, q) with |D[p,q]| maximum, p < q
        max_val = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(D[i, j]) > max_val:
                    max_val = abs(D[i, j])
                    p, q = i, j

        final_residual = _off_diag_frobenius(D)
        residual_history.append(final_residual)

        if final_residual < tol:
            break

        # Compute Givens rotation angle
        if abs(D[p, p] - D[q, q]) < 1e-30:
            theta = math.pi / 4.0
        else:
            tau = (D[q, q] - D[p, p]) / (2.0 * D[p, q])
            t = (1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)))
            if tau < 0:
                t = -t
            theta = math.atan(t)

        c = math.cos(theta)
        s = math.sin(theta)

        # Apply rotation: D <- G^T D G,  V <- V G
        # Build rotation submatrix and apply efficiently
        D_new = D.copy()
        # Update rows/cols p and q
        for r in range(n):
            if r != p and r != q:
                D_new[r, p] = c * D[r, p] - s * D[r, q]
                D_new[p, r] = D_new[r, p]
                D_new[r, q] = s * D[r, p] + c * D[r, q]
                D_new[q, r] = D_new[r, q]

        D_new[p, p] = c * c * D[p, p] - 2 * s * c * D[p, q] + s * s * D[q, q]
        D_new[q, q] = s * s * D[p, p] + 2 * s * c * D[p, q] + c * c * D[q, q]
        D_new[p, q] = 0.0
        D_new[q, p] = 0.0
        D = D_new

        # Update eigenvector matrix
        V_new = V.copy()
        V_new[:, p] = c * V[:, p] - s * V[:, q]
        V_new[:, q] = s * V[:, p] + c * V[:, q]
        V = V_new

    # Extract eigenvalues (diagonal of D) and sort ascending
    eigenvalues = np.diag(D)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = V[:, order]  # columns are eigenvectors

    converged = final_residual < tol

    # Validate against numpy
    eig_numpy, _ = np.linalg.eigh(A)
    err = _rel_error_vec(eigenvalues, eig_numpy)

    convergence = ConvergenceInfo(
        converged=converged,
        iterations=sweep,
        final_residual=final_residual,
        residual_history=residual_history,
        tolerance_used=tol,
        message=(
            f"Jacobi converged in {sweep} sweeps; "
            f"off-diagonal Frobenius norm = {final_residual:.2e}."
            if converged else
            f"WARNING: Jacobi did not converge after {sweep} sweeps "
            f"(off-diagonal norm = {final_residual:.2e})."
        ),
    )

    result = PhysicsResult(
        function_name="jacobi_eigenvalue",
        equation_latex=r"A\mathbf{v} = \lambda\mathbf{v}",
        parameters={"A": A.tolist(), "tol": tol, "max_iter": max_iter},
        numerical_result=eigenvalues.tolist(),
        arrays={},
        scalars={
            "n_eigenvalues": float(len(eigenvalues)),
            "off_diag_frobenius_final": final_residual,
        },
        units={},
        error_vs_analytical=err,
        convergence=convergence,
        metadata={
            "eigenvectors": eigenvectors.tolist(),
            "method": "Classical Jacobi rotations",
        },
        assumptions=["Matrix must be real symmetric"],
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 6. Power Iteration
# ---------------------------------------------------------------------------

def power_iteration(
    A,
    v0=None,
    tol: float = 1e-10,
    max_iter: int = 1000,
    shift: float = 0.0,
) -> PhysicsResult:
    r"""Find the dominant eigenvalue/eigenvector via power iteration.

    Parameters
    ----------
    A : array_like, shape (n, n)
    v0 : array_like, shape (n,), optional
        Starting vector. Random unit vector if None.
    tol : float
        Convergence tolerance on eigenvalue change per iteration.
    max_iter : int
        Maximum number of iterations.
    shift : float
        Applies a shift: computes dominant eigenvalue of (A - shift*I).
        The reported eigenvalue is corrected back: λ = λ_(A-sI) + shift.

    Returns
    -------
    PhysicsResult
        numerical_result: dominant eigenvalue (float).
        arrays["eigenvalue_history"]: eigenvalue estimate each iteration.
        error_vs_analytical: |λ_numerical - λ_numpy| / |λ_numpy|.
        convergence: ConvergenceInfo.
    """
    A = _to_float_array(A)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("A must be square")

    A_shifted = A - shift * np.eye(n)

    if v0 is None:
        rng = np.random.default_rng(42)
        v = rng.standard_normal(n)
    else:
        v = _to_float_array(v0).ravel().copy()

    norm = np.linalg.norm(v)
    if norm < 1e-15:
        raise ValueError("Initial vector v0 is zero")
    v = v / norm

    eigenvalue_history: list[float] = []
    residual_history: list[float] = []
    lambda_prev = float("inf")
    lambda_cur = 0.0
    final_residual = float("inf")

    for it in range(1, max_iter + 1):
        w = A_shifted @ v
        lambda_cur = float(np.dot(v, w))   # Rayleigh quotient
        eigenvalue_history.append(lambda_cur + shift)

        norm_w = np.linalg.norm(w)
        if norm_w < 1e-15:
            break
        v = w / norm_w

        res = abs(lambda_cur - lambda_prev)
        residual_history.append(res)
        final_residual = res

        if res < tol:
            break
        lambda_prev = lambda_cur

    dominant_eigenvalue = lambda_cur + shift

    # Validate: compare against numpy
    eig_vals = np.linalg.eigvals(A)
    numpy_dominant = float(np.real(eig_vals[np.argmax(np.abs(eig_vals))]))
    err = _rel_error_scalar(dominant_eigenvalue, numpy_dominant)

    converged = final_residual < tol

    convergence = ConvergenceInfo(
        converged=converged,
        iterations=it,
        final_residual=final_residual,
        residual_history=residual_history,
        tolerance_used=tol,
        message=(
            f"Power iteration converged in {it} iterations; "
            f"eigenvalue change = {final_residual:.2e}."
            if converged else
            f"WARNING: Power iteration did not converge after {it} iterations "
            f"(eigenvalue change = {final_residual:.2e})."
        ),
    )

    result = PhysicsResult(
        function_name="power_iteration",
        equation_latex=r"\mathbf{v}_{k+1} = \frac{A\mathbf{v}_k}{\|A\mathbf{v}_k\|}",
        parameters={"A": A.tolist(), "tol": tol, "max_iter": max_iter, "shift": shift},
        numerical_result=dominant_eigenvalue,
        arrays={
            "eigenvalue_history": eigenvalue_history,
        },
        scalars={
            "dominant_eigenvalue": dominant_eigenvalue,
            "shift": shift,
        },
        units={},
        error_vs_analytical=err,
        convergence=convergence,
        metadata={
            "eigenvector": v.tolist(),
            "method": "Power iteration" + (f" with shift {shift}" if shift != 0.0 else ""),
        },
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 7. Coupled Oscillators (Physics Application Wrapper)
# ---------------------------------------------------------------------------

def solve_coupled_oscillators(
    masses: list[float],
    spring_constants: list[float],
    fixed_ends: bool = True,
) -> PhysicsResult:
    r"""Solve the normal modes of N coupled oscillators.

    Parameters
    ----------
    masses : list of float, length N
        Masses m_1, ..., m_N (kg).
    spring_constants : list of float, length N+1 (fixed_ends=True) or N-1 (False)
        Spring constants. With fixed_ends=True: k_0, k_1, ..., k_N where k_0 and k_N
        connect the first/last mass to fixed walls; k_i connects mass i and i+1.
    fixed_ends : bool
        Whether the first and last masses are attached to fixed walls.

    Returns
    -------
    PhysicsResult
        numerical_result: normal mode frequencies [Hz] as a list.
        arrays["mode_shapes"]: eigenvector matrix (each column a mode shape).
        plot_path: bar chart of frequencies + lowest mode shape.

    Physics
    -------
    K x = omega^2 M x  =>  (M^{-1/2} K M^{-1/2}) u = omega^2 u,  x = M^{-1/2} u
    Normal mode frequencies: f_n = omega_n / (2*pi), omega_n = sqrt(lambda_n).

    Analytical check (2 equal masses, 3 equal springs, fixed ends):
        omega_1 = sqrt(k/m),  omega_2 = sqrt(3 k/m)
    """
    masses = [float(m) for m in masses]
    spring_constants = [float(k) for k in spring_constants]
    N = len(masses)

    if any(m <= 0 for m in masses):
        raise ValueError("All masses must be positive")
    if any(k <= 0 for k in spring_constants):
        raise ValueError("All spring constants must be positive")

    if fixed_ends:
        if len(spring_constants) != N + 1:
            raise ValueError(
                f"With fixed_ends=True and N={N} masses, "
                f"need N+1={N + 1} spring constants, got {len(spring_constants)}"
            )
    else:
        if len(spring_constants) != N - 1:
            raise ValueError(
                f"With fixed_ends=False and N={N} masses, "
                f"need N-1={N - 1} spring constants, got {len(spring_constants)}"
            )

    # Build mass matrix M (diagonal) and stiffness matrix K (tridiagonal)
    M_diag = np.array(masses)
    M = np.diag(M_diag)

    K = np.zeros((N, N))
    if fixed_ends:
        k = spring_constants
        for i in range(N):
            K[i, i] += k[i] + k[i + 1]
            if i > 0:
                K[i, i - 1] -= k[i]
                K[i - 1, i] -= k[i]
    else:
        k = spring_constants
        for i in range(N - 1):
            K[i, i] += k[i]
            K[i + 1, i + 1] += k[i]
            K[i, i + 1] -= k[i]
            K[i + 1, i] -= k[i]

    # Transform to standard eigenvalue problem: M^{-1/2} K M^{-1/2}
    M_sqrt_inv = np.diag(1.0 / np.sqrt(M_diag))
    A_std = M_sqrt_inv @ K @ M_sqrt_inv

    # Symmetrize to avoid numerical asymmetry
    A_std = 0.5 * (A_std + A_std.T)

    # Solve using jacobi_eigenvalue
    jac_result = jacobi_eigenvalue(A_std, tol=1e-12, max_iter=5000)
    eigenvalues = np.array(jac_result.numerical_result)
    eigenvectors_std = np.array(jac_result.metadata["eigenvectors"])

    # Clip tiny negatives from rounding before sqrt
    eigenvalues = np.maximum(eigenvalues, 0.0)
    omega_n = np.sqrt(eigenvalues)
    freq_hz = omega_n / (2.0 * math.pi)

    # Transform eigenvectors back to physical coordinates x = M^{-1/2} u
    mode_shapes = M_sqrt_inv @ eigenvectors_std  # columns are physical mode shapes

    # Normalise mode shapes: each column divided by its Euclidean norm
    for col in range(N):
        norm = np.linalg.norm(mode_shapes[:, col])
        if norm > 1e-15:
            mode_shapes[:, col] /= norm

    # Analytical check for 2-mass equal spring system
    analytical_freqs = None
    err = None
    if N == 2 and fixed_ends:
        m1, m2 = masses[0], masses[1]
        k0, k1, k2 = spring_constants
        if abs(m1 - m2) < 1e-10 * m1 and abs(k0 - k1) < 1e-10 * k0 and abs(k1 - k2) < 1e-10 * k1:
            m, kk = m1, k0
            omega1_an = math.sqrt(kk / m)
            omega2_an = math.sqrt(3 * kk / m)
            analytical_freqs = [omega1_an / (2 * math.pi), omega2_an / (2 * math.pi)]
            err = max(
                _rel_error_scalar(freq_hz[0], analytical_freqs[0]),
                _rel_error_scalar(freq_hz[1], analytical_freqs[1]),
            )

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Coupled Oscillators — {N} masses, {len(spring_constants)} springs")

    ax1, ax2 = axes
    mode_indices = np.arange(1, N + 1)
    ax1.bar(mode_indices, freq_hz, color="steelblue", edgecolor="navy")
    ax1.set_xlabel("Mode number")
    ax1.set_ylabel("Frequency (Hz)")
    ax1.set_title("Normal Mode Frequencies")
    ax1.set_xticks(mode_indices)
    ax1.grid(True, alpha=0.35, axis="y")

    # Plot the lowest (first) mode shape
    mass_indices = np.arange(1, N + 1)
    ax2.bar(mass_indices, mode_shapes[:, 0], color="salmon", edgecolor="darkred")
    ax2.set_xlabel("Mass index")
    ax2.set_ylabel("Displacement amplitude")
    ax2.set_title(f"Mode 1 shape (f = {freq_hz[0]:.4g} Hz)")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xticks(mass_indices)
    ax2.grid(True, alpha=0.35, axis="y")

    fig.tight_layout()
    plot_path = save_figure(fig, "coupled_oscillators.png", subdir="linear_algebra")

    # CSV
    csv_data: dict[str, Any] = {"mode_number": list(range(1, N + 1)),
                                  "frequency_Hz": freq_hz.tolist(),
                                  "omega_rad_s": omega_n.tolist()}
    csv_path = save_csv(csv_data, "coupled_oscillators.csv", subdir="linear_algebra")

    result = PhysicsResult(
        function_name="solve_coupled_oscillators",
        equation_latex=r"\mathbf{K}\mathbf{x} = \omega^2 \mathbf{M}\mathbf{x}",
        parameters={
            "masses": masses,
            "spring_constants": spring_constants,
            "fixed_ends": fixed_ends,
        },
        numerical_result=freq_hz.tolist(),
        arrays={
            "mode_shapes": mode_shapes.tolist(),
            "omega_n": omega_n.tolist(),
            "freq_hz": freq_hz.tolist(),
        },
        scalars={f"freq_mode_{i + 1}_Hz": float(f) for i, f in enumerate(freq_hz)},
        units={"freq": "Hz", "omega": "rad/s", "masses": "kg", "spring_constants": "N/m"},
        analytical_value=analytical_freqs,
        error_vs_analytical=err,
        assumptions=[
            "Small oscillations",
            "Linear spring force (Hooke's law)",
            "No damping",
        ],
        plot_path=plot_path,
        csv_path=csv_path,
        metadata={
            "K_matrix": K.tolist(),
            "M_matrix": M.tolist(),
            "eigenvalues_omega_sq": eigenvalues.tolist(),
        },
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# TOOL_REGISTRY — register all 7 functions
# ---------------------------------------------------------------------------

register(
    name="gaussian_elimination",
    description=(
        "Solve A x = b via augmented-matrix row reduction with optional partial pivoting; "
        "detects singular matrices."
    ),
    equation=r"A\mathbf{x} = \mathbf{b}",
    category="numerical_methods/linear_algebra",
    parameters={
        "A": {"type": "array", "description": "Square coefficient matrix (n x n)"},
        "b": {"type": "array", "description": "Right-hand side vector (n,)"},
        "partial_pivot": {
            "type": "bool",
            "description": "Use partial pivoting for stability",
            "default": True,
        },
    },
    returns=(
        "numerical_result: solution x; arrays['x','residual_per_row']; "
        "scalars['max_residual']; error_vs_analytical vs np.linalg.solve"
    ),
    fn=gaussian_elimination,
)

register(
    name="lu_decomposition",
    description=(
        "Solve A x = b via Doolittle LU decomposition with partial pivoting (from scratch); "
        "stores L, U, P factors in metadata."
    ),
    equation=r"PA = LU,\quad L\mathbf{y}=P\mathbf{b},\quad U\mathbf{x}=\mathbf{y}",
    category="numerical_methods/linear_algebra",
    parameters={
        "A": {"type": "array", "description": "Square coefficient matrix (n x n)"},
        "b": {"type": "array", "description": "Right-hand side vector (n,)"},
    },
    returns=(
        "numerical_result: solution x; metadata['L','U','P']; "
        "arrays['x','residual_per_row']; error_vs_analytical vs np.linalg.solve"
    ),
    fn=lu_decomposition,
)

register(
    name="cholesky_decomposition",
    description=(
        "Solve A x = b for symmetric positive-definite A via Cholesky A = LL^T (from scratch); "
        "raises ValueError if A is not SPD."
    ),
    equation=r"A = LL^T,\quad L\mathbf{y}=\mathbf{b},\quad L^T\mathbf{x}=\mathbf{y}",
    category="numerical_methods/linear_algebra",
    parameters={
        "A": {
            "type": "array",
            "description": "Symmetric positive-definite matrix (n x n)",
        },
        "b": {"type": "array", "description": "Right-hand side vector (n,)"},
    },
    returns=(
        "numerical_result: solution x; metadata['L']; "
        "arrays['x','residual_per_row']; error_vs_analytical vs np.linalg.solve"
    ),
    fn=cholesky_decomposition,
)

register(
    name="qr_decomposition",
    description=(
        "QR decomposition via modified Gram-Schmidt (from scratch); "
        "validates reconstruction error and orthogonality of Q."
    ),
    equation=r"A = QR",
    category="numerical_methods/linear_algebra",
    parameters={
        "A": {
            "type": "array",
            "description": "Matrix to decompose (m x n, m >= n, full column rank)",
        },
    },
    returns=(
        "numerical_result: {'Q': ..., 'R': ...}; "
        "scalars['Q_orthogonality_error','reconstruction_error']; "
        "error_vs_analytical: max(|A - QR|) / max(|A|)"
    ),
    fn=qr_decomposition,
)

register(
    name="jacobi_eigenvalue",
    description=(
        "Find all eigenvalues/vectors of a symmetric matrix via classical Jacobi rotations "
        "(from scratch); returns eigenvalues sorted ascending."
    ),
    equation=r"A\mathbf{v} = \lambda\mathbf{v}",
    category="numerical_methods/linear_algebra",
    parameters={
        "A": {
            "type": "array",
            "description": "Real symmetric matrix (n x n)",
        },
        "tol": {
            "type": "float",
            "description": "Convergence tolerance on off-diagonal Frobenius norm",
            "default": 1e-10,
            "min": 1e-15,
        },
        "max_iter": {
            "type": "int",
            "description": "Maximum number of Jacobi sweeps",
            "default": 1000,
            "min": 1,
        },
    },
    returns=(
        "numerical_result: eigenvalues list (sorted ascending); "
        "metadata['eigenvectors']; convergence; "
        "error_vs_analytical vs np.linalg.eigh"
    ),
    fn=jacobi_eigenvalue,
)

register(
    name="power_iteration",
    description=(
        "Find the dominant eigenvalue/eigenvector of a matrix via power iteration; "
        "supports optional spectral shift to isolate other eigenvalues."
    ),
    equation=r"\mathbf{v}_{k+1} = \frac{A\mathbf{v}_k}{\|A\mathbf{v}_k\|}",
    category="numerical_methods/linear_algebra",
    parameters={
        "A": {"type": "array", "description": "Square matrix (n x n)"},
        "v0": {
            "type": "array",
            "description": "Initial vector (random if None)",
            "default": None,
        },
        "tol": {
            "type": "float",
            "description": "Convergence tolerance on eigenvalue change",
            "default": 1e-10,
            "min": 1e-15,
        },
        "max_iter": {
            "type": "int",
            "description": "Maximum number of iterations",
            "default": 1000,
            "min": 1,
        },
        "shift": {
            "type": "float",
            "description": "Spectral shift; computes dominant eigenvalue of (A - shift*I)",
            "default": 0.0,
        },
    },
    returns=(
        "numerical_result: dominant eigenvalue (float); "
        "arrays['eigenvalue_history']; convergence; "
        "error_vs_analytical vs np.linalg dominant eigenvalue"
    ),
    fn=power_iteration,
)

register(
    name="solve_coupled_oscillators",
    description=(
        "Compute normal-mode frequencies and mode shapes of N coupled oscillators "
        "by solving the generalised eigenvalue problem K x = omega^2 M x."
    ),
    equation=r"\mathbf{K}\mathbf{x} = \omega^2 \mathbf{M}\mathbf{x}",
    category="numerical_methods/linear_algebra",
    parameters={
        "masses": {
            "type": "array",
            "description": "Masses [m_1, ..., m_N] in kg",
            "unit": "kg",
        },
        "spring_constants": {
            "type": "array",
            "description": (
                "Spring constants. With fixed_ends=True: [k_0,k_1,...,k_N] (N+1 values); "
                "without fixed ends: [k_1,...,k_{N-1}] (N-1 values)."
            ),
            "unit": "N/m",
        },
        "fixed_ends": {
            "type": "bool",
            "description": "Whether end masses are attached to fixed walls",
            "default": True,
        },
    },
    returns=(
        "numerical_result: normal mode frequencies [Hz]; "
        "arrays['mode_shapes','omega_n','freq_hz']; "
        "scalars['freq_mode_i_Hz']; plot_path; csv_path; "
        "error_vs_analytical (equal-mass equal-spring 2-mass case only)"
    ),
    fn=solve_coupled_oscillators,
)
