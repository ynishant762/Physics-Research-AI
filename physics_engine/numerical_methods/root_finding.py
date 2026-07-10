"""
Root-Finding Methods — physics_engine.numerical_methods.root_finding
=====================================================================

Low-level solvers (return PhysicsResult):
    bisection, newton_raphson, secant_method, false_position

High-level physics wrappers (return PhysicsResult with plots):
    find_kepler_eccentric_anomaly, find_quantum_well_energy,
    find_transcendental_root
"""

from __future__ import annotations

import math
from typing import Callable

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

def _finite_diff_derivative(f: Callable[[float], float], x: float, h: float = 1e-7) -> float:
    """Central-difference approximation of f'(x)."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


# ---------------------------------------------------------------------------
# 1. Bisection Method
# ---------------------------------------------------------------------------

def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> PhysicsResult:
    """Bisection root-finding: bracket [a,b] halved until |f(c)| < tol."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            f"Bisection requires f(a)*f(b) <= 0; got f({a})={fa:.4g}, f({b})={fb:.4g}"
        )

    residual_history: list[float] = []
    midpoints: list[float] = []
    converged = False
    root = (a + b) / 2.0

    for n in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = f(c)
        midpoints.append(c)
        residual_history.append(abs(fc))

        if abs(fc) < tol or (b - a) / 2.0 < tol:
            root = c
            converged = True
            break

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    if not converged:
        root = (a + b) / 2.0

    conv = ConvergenceInfo(
        converged=converged,
        iterations=len(residual_history),
        final_residual=abs(f(root)),
        residual_history=residual_history,
        tolerance_used=tol,
        message="Converged." if converged else f"Did not converge after {max_iter} iterations.",
    )

    return PhysicsResult(
        function_name="bisection",
        equation_latex=r"f(c) = 0, \quad c = \frac{a+b}{2}",
        parameters={"a": a, "b": b, "tol": tol, "max_iter": max_iter},
        numerical_result=root,
        arrays={"midpoints": midpoints},
        scalars={"root": root},
        units={"root": "dimensionless"},
        error_estimate=abs(f(root)),
        convergence=conv,
    ).build_accuracy_statement()


# ---------------------------------------------------------------------------
# 2. Newton-Raphson Method
# ---------------------------------------------------------------------------

def newton_raphson(
    f: Callable[[float], float],
    df: Callable[[float], float] | None,
    x0: float,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> PhysicsResult:
    """Newton-Raphson: x_{n+1} = x_n - f(x_n)/f'(x_n).

    If df is None, f'(x) is approximated by central finite differences.
    """
    if df is None:
        _df: Callable[[float], float] = lambda x: _finite_diff_derivative(f, x)
    else:
        _df = df

    x = float(x0)
    x_iterates: list[float] = [x]
    residuals: list[float] = [abs(f(x))]
    converged = False

    for n in range(1, max_iter + 1):
        fx = f(x)
        dfx = _df(x)
        if dfx == 0.0:
            break
        x_new = x - fx / dfx
        res = abs(f(x_new))
        x_iterates.append(x_new)
        residuals.append(res)

        if abs(x_new) > 1e15:
            # Diverging
            x = x_new
            break

        x = x_new
        if res < tol:
            converged = True
            break

    root = x
    conv = ConvergenceInfo(
        converged=converged,
        iterations=len(residuals) - 1,  # number of update steps
        final_residual=abs(f(root)),
        residual_history=residuals,
        tolerance_used=tol,
        message="Converged." if converged else f"Did not converge after {max_iter} iterations.",
    )

    return PhysicsResult(
        function_name="newton_raphson",
        equation_latex=r"x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}",
        parameters={"x0": x0, "tol": tol, "max_iter": max_iter, "use_finite_diff": df is None},
        numerical_result=root,
        arrays={"x_iterates": x_iterates, "residuals": residuals},
        scalars={"root": root},
        units={"root": "dimensionless"},
        error_estimate=abs(f(root)),
        convergence=conv,
    ).build_accuracy_statement()


# ---------------------------------------------------------------------------
# 3. Secant Method
# ---------------------------------------------------------------------------

def secant_method(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> PhysicsResult:
    """Secant method: x_{n+1} = x_n - f(x_n)*(x_n - x_{n-1})/(f(x_n)-f(x_{n-1}))."""
    xp, xn = float(x0), float(x1)
    x_iterates: list[float] = [xp, xn]
    residuals: list[float] = [abs(f(xp)), abs(f(xn))]
    converged = False
    root = xn

    for n in range(1, max_iter + 1):
        fp, fn = f(xp), f(xn)
        denom = fn - fp
        if abs(denom) < 1e-15:
            # Near-zero denominator — cannot continue
            break
        x_new = xn - fn * (xn - xp) / denom
        res = abs(f(x_new))
        x_iterates.append(x_new)
        residuals.append(res)

        xp, xn = xn, x_new
        if res < tol:
            root = x_new
            converged = True
            break

    if not converged:
        root = xn

    conv = ConvergenceInfo(
        converged=converged,
        iterations=len(residuals) - 2,  # steps taken (excluding two starting points)
        final_residual=abs(f(root)),
        residual_history=residuals,
        tolerance_used=tol,
        message="Converged." if converged else f"Did not converge after {max_iter} iterations.",
    )

    return PhysicsResult(
        function_name="secant_method",
        equation_latex=r"x_{n+1} = x_n - f(x_n)\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}",
        parameters={"x0": x0, "x1": x1, "tol": tol, "max_iter": max_iter},
        numerical_result=root,
        arrays={"x_iterates": x_iterates, "residuals": residuals},
        scalars={"root": root},
        units={"root": "dimensionless"},
        error_estimate=abs(f(root)),
        convergence=conv,
    ).build_accuracy_statement()


# ---------------------------------------------------------------------------
# 4. False Position (Regula Falsi) with Illinois Modification
# ---------------------------------------------------------------------------

def false_position(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> PhysicsResult:
    """Regula Falsi with Illinois modification for one-sided stagnation.

    Equation: c = b - f(b)*(b-a)/(f(b)-f(a))
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            f"false_position requires f(a)*f(b) <= 0; got f({a})={fa:.4g}, f({b})={fb:.4g}"
        )

    residual_history: list[float] = []
    converged = False
    root = a
    # Illinois modification: track which side stagnated
    side = 0  # 0 = neutral, -1 = left stagnated, +1 = right stagnated

    for n in range(1, max_iter + 1):
        denom = fb - fa
        if abs(denom) < 1e-15:
            break
        c = b - fb * (b - a) / denom
        fc = f(c)
        residual_history.append(abs(fc))

        if abs(fc) < tol:
            root = c
            converged = True
            break

        if fa * fc < 0:
            b, fb = c, fc
            if side == -1:
                # Illinois: halve the retained side's function value
                fa /= 2.0
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb /= 2.0
            side = 1

    if not converged:
        root = c if residual_history else (a + b) / 2.0

    conv = ConvergenceInfo(
        converged=converged,
        iterations=len(residual_history),
        final_residual=abs(f(root)),
        residual_history=residual_history,
        tolerance_used=tol,
        message="Converged." if converged else f"Did not converge after {max_iter} iterations.",
    )

    return PhysicsResult(
        function_name="false_position",
        equation_latex=r"c = b - f(b)\frac{b-a}{f(b)-f(a)}",
        parameters={"a": a, "b": b, "tol": tol, "max_iter": max_iter},
        numerical_result=root,
        arrays={"residual_history": residual_history},
        scalars={"root": root},
        units={"root": "dimensionless"},
        error_estimate=abs(f(root)),
        convergence=conv,
    ).build_accuracy_statement()


# ---------------------------------------------------------------------------
# 5. Physics wrapper — Kepler's Eccentric Anomaly
# ---------------------------------------------------------------------------

def find_kepler_eccentric_anomaly(
    M_deg: float,
    eccentricity: float,
    method: str = "newton",
    tol: float = 1e-10,
) -> PhysicsResult:
    """Solve Kepler's equation M = E - e*sin(E) for eccentric anomaly E.

    Parameters
    ----------
    M_deg       : Mean anomaly in degrees.
    eccentricity: Orbital eccentricity (0 <= e < 1).
    method      : 'newton', 'bisection', 'secant', or 'false_position'.
    tol         : Convergence tolerance for residual |f(E)|.
    """
    if not (0.0 <= eccentricity < 1.0):
        raise ValueError(f"Eccentricity must be in [0, 1); got {eccentricity}")

    M = math.radians(M_deg)
    e = eccentricity

    # f(E) = E - e*sin(E) - M
    def f(E: float) -> float:
        return E - e * math.sin(E) - M

    def df(E: float) -> float:
        return 1.0 - e * math.cos(E)

    # Initial guess
    E0 = M if e <= 0.8 else math.pi

    # Solve
    if method == "newton":
        result = newton_raphson(f, df, E0, tol=tol, max_iter=100)
    elif method == "bisection":
        result = bisection(f, 0.0, 2.0 * math.pi, tol=tol, max_iter=1000)
    elif method == "secant":
        result = secant_method(f, E0, E0 + 0.1, tol=tol, max_iter=100)
    elif method == "false_position":
        result = false_position(f, 0.0, 2.0 * math.pi, tol=tol, max_iter=1000)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose from newton, bisection, secant, false_position.")

    E_sol = float(result.numerical_result)

    # Analytical verification
    residual_check = abs(E_sol - e * math.sin(E_sol) - M)

    # True anomaly
    # nu = 2 * atan( sqrt((1+e)/(1-e)) * tan(E/2) )
    nu = 2.0 * math.atan2(
        math.sqrt(1.0 + e) * math.sin(E_sol / 2.0),
        math.sqrt(1.0 - e) * math.cos(E_sol / 2.0),
    )

    # Plot convergence history
    residual_history = result.convergence.residual_history if result.convergence else []
    fig, ax = styled_figure(title=r"Kepler Eccentric Anomaly — Convergence History")
    if residual_history:
        iters = list(range(len(residual_history)))
        positive = [r for r in residual_history if r > 0]
        if positive:
            ax.semilogy(iters, residual_history, "o-", color="steelblue", markersize=4)
            ax.set_xlabel("Iteration")
            ax.set_ylabel(r"$|f(E_n)|$")
            ax.set_title(
                rf"Kepler: $M={M_deg:.1f}°$, $e={e}$ — {method} convergence"
            )
    plot_path = save_figure(fig, f"kepler_M{M_deg:.0f}_e{e:.2f}.png", subdir="root_finding")

    csv_path = None
    if residual_history:
        csv_path = save_csv(
            {"iteration": list(range(len(residual_history))), "residual": residual_history},
            f"kepler_M{M_deg:.0f}_e{e:.2f}.csv",
            subdir="root_finding",
        )

    return PhysicsResult(
        function_name="find_kepler_eccentric_anomaly",
        equation_latex=r"M = E - e\sin E",
        parameters={"M_deg": M_deg, "eccentricity": eccentricity, "method": method, "tol": tol},
        numerical_result=E_sol,
        arrays={"convergence_residuals": residual_history},
        scalars={
            "E_deg": math.degrees(E_sol),
            "true_anomaly_deg": math.degrees(nu),
            "M_deg": M_deg,
            "eccentricity": eccentricity,
        },
        units={"E_deg": "degrees", "true_anomaly_deg": "degrees", "M_deg": "degrees"},
        error_estimate=residual_check,
        analytical_value=None,
        error_vs_analytical=None,
        convergence=result.convergence,
        assumptions=[
            "Keplerian orbit",
            "Elliptical orbit (e < 1)",
            "Two-body problem",
        ],
        plot_path=plot_path,
        csv_path=csv_path,
        accuracy_statement=(
            f"Kepler equation residual |E - e*sin(E) - M| = {residual_check:.2e} "
            f"(analytic check at solution)."
        ),
    )


# ---------------------------------------------------------------------------
# 6. Physics wrapper — Finite Square Well Energy Levels
# ---------------------------------------------------------------------------

def find_quantum_well_energy(
    V0_eV: float = 10.0,
    L_nm: float = 1.0,
    mass_amu: float = 1.0,
    n: int = 1,
    method: str = "bisection",
) -> PhysicsResult:
    """Find bound-state energy of a 1D finite square well (even parity, n-th level).

    Transcendental equation: k*tan(k*L/2) = kappa
    where k = sqrt(2*m*E)/hbar, kappa = sqrt(2*m*(V0-E))/hbar.

    Parameters
    ----------
    V0_eV    : Well depth in eV.
    L_nm     : Well width in nm.
    mass_amu : Particle mass in atomic mass units (1 amu = electron mass * 1836).
    n        : Quantum number (1 = ground state, 2 = first excited even-parity state, ...).
    method   : Root-finding method ('bisection', 'newton', 'secant', 'false_position').
    """
    # Physical constants (SI)
    eV_to_J = 1.602176634e-19
    hbar = 1.0545718e-34          # J·s
    amu_to_kg = 1.66053906660e-27

    V0 = V0_eV * eV_to_J         # J
    L = L_nm * 1e-9               # m
    m = mass_amu * amu_to_kg      # kg

    # Coefficient: alpha = sqrt(2*m) / hbar
    alpha = math.sqrt(2.0 * m) / hbar

    # Even-parity equation: k*tan(k*L/2) - kappa = 0
    # For n-th even-parity root, search in n-th branch
    # Branch n is bounded by: E in ((n-1)^2 * pi^2 / (alpha*L/2)^2, n^2 * pi^2 / (alpha*L/2)^2)
    # but also E must be < V0
    half_L = L / 2.0

    def transcendental(E_J: float) -> float:
        if E_J <= 0 or E_J >= V0:
            return float("nan")
        k = alpha * math.sqrt(E_J)
        kappa = alpha * math.sqrt(V0 - E_J)
        return k * math.tan(k * half_L) - kappa

    # Locate the n-th branch of k*tan(k*L/2) = kappa in (0, V0)
    # The tangent branches for even parity occur at k*L/2 in ((n-1)*pi, (n-1/2)*pi)
    # Translate to energy brackets by E = (k/alpha)^2
    eps = 1e-6 * eV_to_J
    branches_found = 0
    a_J = eps
    b_J = None

    # Scan for sign changes using fine grid
    n_scan = 10000
    E_scan = np.linspace(eps, V0 - eps, n_scan)
    f_scan = np.array([transcendental(e) for e in E_scan])

    bracket_pairs: list[tuple[float, float]] = []
    for i in range(len(f_scan) - 1):
        fi, fj = f_scan[i], f_scan[i + 1]
        if not (math.isnan(fi) or math.isnan(fj)):
            if fi * fj < 0 and abs(fi) < 1e30 and abs(fj) < 1e30:
                bracket_pairs.append((float(E_scan[i]), float(E_scan[i + 1])))

    if not bracket_pairs:
        raise ValueError(f"No bound state found for V0={V0_eV} eV, L={L_nm} nm, m={mass_amu} amu.")
    if n > len(bracket_pairs):
        raise ValueError(
            f"Only {len(bracket_pairs)} bound state(s) exist; requested n={n}."
        )

    a_J, b_J = bracket_pairs[n - 1]

    # Solve using selected method
    if method == "bisection":
        sol = bisection(transcendental, a_J, b_J, tol=1e-30, max_iter=2000)
    elif method == "false_position":
        sol = false_position(transcendental, a_J, b_J, tol=1e-30, max_iter=2000)
    elif method in ("newton", "secant"):
        E_mid = (a_J + b_J) / 2.0
        if method == "newton":
            sol = newton_raphson(transcendental, None, E_mid, tol=1e-30, max_iter=200)
        else:
            sol = secant_method(transcendental, a_J, b_J, tol=1e-30, max_iter=200)
    else:
        raise ValueError(f"Unknown method '{method}'.")

    E_sol_J = float(sol.numerical_result)
    E_sol_eV = E_sol_J / eV_to_J

    # Infinite square well comparison: E_n^inf = n^2 * pi^2 * hbar^2 / (2*m*L^2)
    E_inf_J = (n ** 2) * (math.pi ** 2) * (hbar ** 2) / (2.0 * m * L ** 2)
    E_inf_eV = E_inf_J / eV_to_J

    # Plot graphical solution
    E_range = np.linspace(eps, V0 - eps, 2000)
    lhs_vals = []
    rhs_vals = []
    for E_J in E_range:
        k = alpha * math.sqrt(E_J)
        kappa = alpha * math.sqrt(V0 - E_J)
        arg = k * half_L
        # avoid near-singularity at tan -> inf
        if abs(arg % math.pi - math.pi / 2.0) < 0.02:
            lhs_vals.append(float("nan"))
        else:
            lhs_vals.append(k * math.tan(arg))
        rhs_vals.append(kappa)

    E_range_eV = E_range / eV_to_J
    lhs_arr = np.array(lhs_vals, dtype=float)
    rhs_arr = np.array(rhs_vals, dtype=float)

    # Clip for display
    clip = 3.0 * alpha * math.sqrt(V0)
    lhs_arr = np.clip(lhs_arr, -clip, clip)

    fig, ax = styled_figure(title=r"Finite Square Well — Graphical Solution")
    ax.plot(E_range_eV, lhs_arr / (alpha * math.sqrt(V0)), label=r"$k\tan(kL/2)$ (norm.)", color="steelblue")
    ax.plot(E_range_eV, rhs_arr / (alpha * math.sqrt(V0)), label=r"$\kappa$ (norm.)", color="tomato")
    ax.axvline(E_sol_eV, color="green", linestyle="--", label=f"$E_{n}={E_sol_eV:.4f}$ eV")
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalised value")
    ax.set_ylim(-2, 3)
    ax.legend()
    plot_path = save_figure(fig, f"quantum_well_V{V0_eV:.0f}eV_L{L_nm:.1f}nm_n{n}.png", subdir="root_finding")

    return PhysicsResult(
        function_name="find_quantum_well_energy",
        equation_latex=r"k\tan\!\left(\frac{kL}{2}\right) = \kappa, \quad \kappa = \sqrt{\frac{2m(V_0-E)}{\hbar^2}}",
        parameters={
            "V0_eV": V0_eV,
            "L_nm": L_nm,
            "mass_amu": mass_amu,
            "n": n,
            "method": method,
        },
        numerical_result=E_sol_eV,
        arrays={},
        scalars={
            "E_eV": E_sol_eV,
            "E_infinite_well_eV": E_inf_eV,
            "V0_eV": V0_eV,
        },
        units={"E_eV": "eV", "E_infinite_well_eV": "eV", "V0_eV": "eV"},
        error_estimate=abs(transcendental(E_sol_J)),
        convergence=sol.convergence,
        assumptions=[
            "1D finite square well",
            "Particle confined to x ∈ [-L/2, L/2]",
            "Even-parity solution",
        ],
        plot_path=plot_path,
        accuracy_statement=(
            f"Bound-state energy E_{n} = {E_sol_eV:.6f} eV "
            f"(infinite-well comparison: {E_inf_eV:.6f} eV)."
        ),
    )


# ---------------------------------------------------------------------------
# 7. Physics wrapper — Transcendental Root Finder
# ---------------------------------------------------------------------------

def find_transcendental_root(
    equation: str = "x_equals_cosx",
    method: str = "bisection",
    x0: float | None = None,
    a: float | None = None,
    b: float | None = None,
    tol: float = 1e-10,
) -> PhysicsResult:
    """Find roots of standard transcendental equations.

    Parameters
    ----------
    equation : 'x_equals_cosx', 'xexp_equals_1', or 'bessel_j0'.
    method   : 'bisection', 'newton', 'secant', or 'false_position'.
    x0       : Initial guess (used by newton/secant if provided).
    a, b     : Bracket (used by bisection/false_position if provided).
    tol      : Convergence tolerance.
    """
    _EQUATIONS: dict[str, dict] = {
        "x_equals_cosx": {
            "f": lambda x: x - math.cos(x),
            "df": lambda x: 1.0 + math.sin(x),
            "default_a": 0.0,
            "default_b": math.pi / 2.0,
            "default_x0": 0.5,
            "latex": r"x = \cos x",
            "description": "Fixed-point equation x = cos(x), root near 0.7391",
        },
        "xexp_equals_1": {
            "f": lambda x: x * math.exp(x) - 1.0,
            "df": lambda x: math.exp(x) * (1.0 + x),
            "default_a": 0.0,
            "default_b": 1.0,
            "default_x0": 0.5,
            "latex": r"x e^x = 1",
            "description": "x*exp(x)=1, root is 1/W(1) where W is Lambert W; near 0.5671",
        },
        "bessel_j0": {
            "f": None,  # filled below after scipy import
            "df": None,
            "default_a": 2.0,
            "default_b": 3.0,
            "default_x0": 2.4,
            "latex": r"J_0(x) = 0",
            "description": "First positive root of Bessel function J₀(x), near 2.4048",
        },
    }

    if equation not in _EQUATIONS:
        raise ValueError(
            f"Unknown equation '{equation}'. Choose from: {list(_EQUATIONS.keys())}"
        )

    eq = _EQUATIONS[equation]

    if equation == "bessel_j0":
        from scipy.special import j0, j1  # type: ignore
        eq["f"] = lambda x: float(j0(x))
        eq["df"] = lambda x: -float(j1(x))  # d/dx J0(x) = -J1(x)

    f_func: Callable[[float], float] = eq["f"]
    df_func: Callable[[float], float] | None = eq["df"]

    # Resolve parameters
    _a = a if a is not None else eq["default_a"]
    _b = b if b is not None else eq["default_b"]
    _x0 = x0 if x0 is not None else eq["default_x0"]

    # Solve
    if method == "bisection":
        sol = bisection(f_func, _a, _b, tol=tol, max_iter=1000)
    elif method == "newton":
        sol = newton_raphson(f_func, df_func, _x0, tol=tol, max_iter=100)
    elif method == "secant":
        sol = secant_method(f_func, _x0, _x0 + 0.1, tol=tol, max_iter=100)
    elif method == "false_position":
        sol = false_position(f_func, _a, _b, tol=tol, max_iter=1000)
    else:
        raise ValueError(f"Unknown method '{method}'.")

    root = float(sol.numerical_result)
    residual_at_root = abs(f_func(root))

    # Plot f(x) with root marked
    x_plot = np.linspace(_a - 0.5, _b + 0.5, 500)
    y_plot = np.array([f_func(xi) for xi in x_plot])

    fig, ax = styled_figure(title=f"Root of: {eq['description']}")
    ax.plot(x_plot, y_plot, color="steelblue", label=rf"$f(x)$")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(root, color="tomato", linestyle="--", label=f"root = {root:.8f}")
    ax.scatter([root], [f_func(root)], color="tomato", zorder=5)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    plot_path = save_figure(fig, f"transcendental_{equation}_{method}.png", subdir="root_finding")

    return PhysicsResult(
        function_name="find_transcendental_root",
        equation_latex=eq["latex"],
        parameters={
            "equation": equation,
            "method": method,
            "x0": x0,
            "a": a,
            "b": b,
            "tol": tol,
        },
        numerical_result=root,
        arrays={},
        scalars={"root": root, "residual_at_root": residual_at_root},
        units={"root": "dimensionless"},
        error_estimate=residual_at_root,
        convergence=sol.convergence,
        plot_path=plot_path,
        accuracy_statement=f"Root = {root:.10f}; |f(root)| = {residual_at_root:.2e}.",
    )


# ---------------------------------------------------------------------------
# TOOL_REGISTRY registrations
# ---------------------------------------------------------------------------

register(
    name="bisection",
    description="Bisection root-finding: bracket a root and halve the interval iteratively.",
    equation=r"f(c) = 0, \quad c = \frac{a+b}{2}",
    category="numerical_methods/root_finding",
    parameters={
        "a": {"type": "float", "description": "Left bracket endpoint"},
        "b": {"type": "float", "description": "Right bracket endpoint"},
        "tol": {"type": "float", "description": "Convergence tolerance", "default": 1e-10},
        "max_iter": {"type": "int", "description": "Maximum iterations", "default": 1000},
    },
    returns="PhysicsResult with numerical_result=root, arrays['midpoints'], convergence info",
    fn=bisection,
)

register(
    name="newton_raphson",
    description="Newton-Raphson root-finding using derivative (or finite difference if df=None).",
    equation=r"x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}",
    category="numerical_methods/root_finding",
    parameters={
        "x0": {"type": "float", "description": "Initial guess"},
        "tol": {"type": "float", "description": "Convergence tolerance", "default": 1e-10},
        "max_iter": {"type": "int", "description": "Maximum iterations", "default": 100},
    },
    returns="PhysicsResult with numerical_result=root, arrays['x_iterates','residuals'], convergence info",
    fn=newton_raphson,
)

register(
    name="secant_method",
    description="Secant method for root-finding using two initial points.",
    equation=r"x_{n+1} = x_n - f(x_n)\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}",
    category="numerical_methods/root_finding",
    parameters={
        "x0": {"type": "float", "description": "First initial point"},
        "x1": {"type": "float", "description": "Second initial point"},
        "tol": {"type": "float", "description": "Convergence tolerance", "default": 1e-10},
        "max_iter": {"type": "int", "description": "Maximum iterations", "default": 100},
    },
    returns="PhysicsResult with numerical_result=root, arrays['x_iterates','residuals'], convergence info",
    fn=secant_method,
)

register(
    name="false_position",
    description="Regula Falsi (false position) with Illinois modification for bracketed root-finding.",
    equation=r"c = b - f(b)\frac{b-a}{f(b)-f(a)}",
    category="numerical_methods/root_finding",
    parameters={
        "a": {"type": "float", "description": "Left bracket endpoint"},
        "b": {"type": "float", "description": "Right bracket endpoint"},
        "tol": {"type": "float", "description": "Convergence tolerance", "default": 1e-10},
        "max_iter": {"type": "int", "description": "Maximum iterations", "default": 1000},
    },
    returns="PhysicsResult with numerical_result=root, arrays['residual_history'], convergence info",
    fn=false_position,
)

register(
    name="find_kepler_eccentric_anomaly",
    description="Solve Kepler's equation M = E - e*sin(E) for eccentric anomaly E.",
    equation=r"M = E - e\sin E",
    category="numerical_methods/root_finding",
    parameters={
        "M_deg": {"type": "float", "description": "Mean anomaly in degrees", "unit": "degrees", "min": 0, "max": 360},
        "eccentricity": {"type": "float", "description": "Orbital eccentricity", "min": 0.0, "max": 0.9999},
        "method": {"type": "str", "description": "Root-finding method", "default": "newton"},
        "tol": {"type": "float", "description": "Convergence tolerance", "default": 1e-10},
    },
    returns="PhysicsResult with scalars['E_deg','true_anomaly_deg','M_deg','eccentricity'], convergence plot",
    fn=find_kepler_eccentric_anomaly,
)

register(
    name="find_quantum_well_energy",
    description="Find bound-state energy levels of a 1D finite square well via transcendental equation.",
    equation=r"k\tan\!\left(\frac{kL}{2}\right) = \kappa",
    category="numerical_methods/root_finding",
    parameters={
        "V0_eV": {"type": "float", "description": "Well depth in eV", "default": 10.0, "unit": "eV"},
        "L_nm": {"type": "float", "description": "Well width in nm", "default": 1.0, "unit": "nm"},
        "mass_amu": {"type": "float", "description": "Particle mass in atomic mass units", "default": 1.0, "unit": "amu"},
        "n": {"type": "int", "description": "Quantum number (1 = ground state)", "default": 1},
        "method": {"type": "str", "description": "Root-finding method", "default": "bisection"},
    },
    returns="PhysicsResult with scalars['E_eV','E_infinite_well_eV'], graphical solution plot",
    fn=find_quantum_well_energy,
)

register(
    name="find_transcendental_root",
    description="Find root of a standard transcendental equation (x=cos(x), x*exp(x)=1, Bessel J0).",
    equation=r"f(x) = 0",
    category="numerical_methods/root_finding",
    parameters={
        "equation": {
            "type": "str",
            "description": "Equation key: 'x_equals_cosx', 'xexp_equals_1', or 'bessel_j0'",
            "default": "x_equals_cosx",
        },
        "method": {"type": "str", "description": "Root-finding method", "default": "bisection"},
        "x0": {"type": "float", "description": "Initial guess (for newton/secant)", "default": None},
        "a": {"type": "float", "description": "Left bracket (for bisection/false_position)", "default": None},
        "b": {"type": "float", "description": "Right bracket (for bisection/false_position)", "default": None},
        "tol": {"type": "float", "description": "Convergence tolerance", "default": 1e-10},
    },
    returns="PhysicsResult with scalars['root','residual_at_root'], plot of f(x) with root marked",
    fn=find_transcendental_root,
)
