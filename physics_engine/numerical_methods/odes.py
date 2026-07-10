"""
ODE Solvers — physics_engine.numerical_methods.odes
====================================================

Low-level solvers (return PhysicsResult):
    euler_method, heun_method, midpoint_method, rk2_method, rk4_method, rk45_adaptive

High-level physics wrappers (return PhysicsResult with analytical comparison + plots):
    solve_shm, solve_pendulum, solve_radioactive_decay, solve_logistic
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

def _make_t_array(t_span: tuple[float, float], dt: float) -> np.ndarray:
    """Return evenly-spaced time array covering t_span with step dt."""
    t0, tf = t_span
    n = max(2, int(round((tf - t0) / dt)) + 1)
    return np.linspace(t0, tf, n)


def _ensure_array(y0) -> np.ndarray:
    y = np.asarray(y0, dtype=float)
    if y.ndim == 0:
        y = y.reshape(1)
    return y.copy()


def _rel_error(numerical: np.ndarray, analytical: np.ndarray) -> float:
    """max |num - exact| / max |exact|"""
    denom = np.max(np.abs(analytical))
    if denom == 0.0:
        return float(np.max(np.abs(numerical)))
    return float(np.max(np.abs(numerical - analytical)) / denom)


# ---------------------------------------------------------------------------
# 1. Euler Method
# ---------------------------------------------------------------------------

def euler_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0,
    t_span: tuple[float, float],
    dt: float,
) -> PhysicsResult:
    """Forward Euler integrator: y_{n+1} = y_n + h*f(t_n, y_n).

    Local truncation error is estimated by comparing to one RK4 step
    at each point (expensive but instructive).
    """
    t_arr = _make_t_array(t_span, dt)
    y = _ensure_array(y0)
    n_steps = len(t_arr) - 1
    dim = len(y)

    Y = np.empty((len(t_arr), dim))
    Y[0] = y
    lte_list: list[float] = []

    for i in range(n_steps):
        t_i = t_arr[i]
        h = t_arr[i + 1] - t_arr[i]
        k = f(t_i, Y[i])
        Y_euler = Y[i] + h * k

        # Estimate LTE via one RK4 step
        k1 = k
        k2 = f(t_i + h / 2, Y[i] + h / 2 * k1)
        k3 = f(t_i + h / 2, Y[i] + h / 2 * k2)
        k4 = f(t_i + h, Y[i] + h * k3)
        Y_rk4 = Y[i] + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

        lte = float(np.max(np.abs(Y_euler - Y_rk4)))
        lte_list.append(lte)
        Y[i + 1] = Y_euler

    arrays: dict = {"t": t_arr.tolist(), "y": Y.tolist()}
    scalars: dict = {"dt": dt, "n_steps": float(n_steps),
                     "max_lte": float(max(lte_list)) if lte_list else 0.0}
    step_sizes = [dt] * n_steps

    result = PhysicsResult(
        function_name="euler_method",
        equation_latex=r"y_{n+1} = y_n + h \cdot f(t_n,\, y_n)",
        parameters={"t_span": list(t_span), "dt": dt, "y0": list(_ensure_array(y0))},
        numerical_result=Y[-1].tolist(),
        arrays=arrays,
        scalars=scalars,
        units={"t": "s", "dt": "s"},
        error_estimate=scalars["max_lte"],
        metadata={"method": "Euler (1st order)", "step_sizes": step_sizes},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 2. Heun Method (Improved Euler / RK2-Heun)
# ---------------------------------------------------------------------------

def heun_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0,
    t_span: tuple[float, float],
    dt: float,
) -> PhysicsResult:
    r"""Heun's predictor-corrector (RK2):
    ỹ = y_n + h*f(t_n, y_n)
    y_{n+1} = y_n + h/2 * (f(t_n, y_n) + f(t_{n+1}, ỹ))
    """
    t_arr = _make_t_array(t_span, dt)
    y = _ensure_array(y0)
    n_steps = len(t_arr) - 1
    dim = len(y)

    Y = np.empty((len(t_arr), dim))
    Y[0] = y

    for i in range(n_steps):
        t_i = t_arr[i]
        h = t_arr[i + 1] - t_arr[i]
        k1 = f(t_i, Y[i])
        y_pred = Y[i] + h * k1
        k2 = f(t_i + h, y_pred)
        Y[i + 1] = Y[i] + (h / 2) * (k1 + k2)

    arrays: dict = {"t": t_arr.tolist(), "y": Y.tolist()}
    scalars: dict = {"dt": dt, "n_steps": float(n_steps)}

    result = PhysicsResult(
        function_name="heun_method",
        equation_latex=(
            r"y_{n+1} = y_n + \frac{h}{2}\bigl[f(t_n,y_n) + f(t_n+h,\tilde{y})\bigr]"
        ),
        parameters={"t_span": list(t_span), "dt": dt, "y0": list(_ensure_array(y0))},
        numerical_result=Y[-1].tolist(),
        arrays=arrays,
        scalars=scalars,
        units={"t": "s", "dt": "s"},
        metadata={"method": "Heun (RK2, 2nd order)", "step_sizes": [dt] * n_steps},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 3. Midpoint Method
# ---------------------------------------------------------------------------

def midpoint_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0,
    t_span: tuple[float, float],
    dt: float,
) -> PhysicsResult:
    """Explicit midpoint (modified Euler):
    k1 = f(t_n, y_n)
    y_{n+1} = y_n + h*f(t_n + h/2, y_n + h/2*k1)
    """
    t_arr = _make_t_array(t_span, dt)
    y = _ensure_array(y0)
    n_steps = len(t_arr) - 1
    dim = len(y)

    Y = np.empty((len(t_arr), dim))
    Y[0] = y

    for i in range(n_steps):
        t_i = t_arr[i]
        h = t_arr[i + 1] - t_arr[i]
        k1 = f(t_i, Y[i])
        Y[i + 1] = Y[i] + h * f(t_i + h / 2, Y[i] + (h / 2) * k1)

    arrays: dict = {"t": t_arr.tolist(), "y": Y.tolist()}
    scalars: dict = {"dt": dt, "n_steps": float(n_steps)}

    result = PhysicsResult(
        function_name="midpoint_method",
        equation_latex=(
            r"y_{n+1} = y_n + h\,f\!\left(t_n + \tfrac{h}{2},\; y_n + \tfrac{h}{2}k_1\right)"
        ),
        parameters={"t_span": list(t_span), "dt": dt, "y0": list(_ensure_array(y0))},
        numerical_result=Y[-1].tolist(),
        arrays=arrays,
        scalars=scalars,
        units={"t": "s", "dt": "s"},
        metadata={"method": "Midpoint (2nd order)", "step_sizes": [dt] * n_steps},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 4. RK2 — Ralston's method
# ---------------------------------------------------------------------------

def rk2_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0,
    t_span: tuple[float, float],
    dt: float,
) -> PhysicsResult:
    """Ralston's RK2:
    k1 = f(t, y)
    k2 = f(t + 2h/3, y + 2h/3*k1)
    y_{n+1} = y_n + h*(k1/4 + 3k2/4)
    """
    t_arr = _make_t_array(t_span, dt)
    y = _ensure_array(y0)
    n_steps = len(t_arr) - 1
    dim = len(y)

    Y = np.empty((len(t_arr), dim))
    Y[0] = y

    for i in range(n_steps):
        t_i = t_arr[i]
        h = t_arr[i + 1] - t_arr[i]
        k1 = f(t_i, Y[i])
        k2 = f(t_i + (2 * h / 3), Y[i] + (2 * h / 3) * k1)
        Y[i + 1] = Y[i] + h * (k1 / 4 + 3 * k2 / 4)

    arrays: dict = {"t": t_arr.tolist(), "y": Y.tolist()}
    scalars: dict = {"dt": dt, "n_steps": float(n_steps)}

    result = PhysicsResult(
        function_name="rk2_method",
        equation_latex=(
            r"y_{n+1} = y_n + h\!\left(\frac{k_1}{4} + \frac{3k_2}{4}\right),\quad"
            r"k_2 = f\!\left(t+\tfrac{2h}{3},\,y+\tfrac{2h}{3}k_1\right)"
        ),
        parameters={"t_span": list(t_span), "dt": dt, "y0": list(_ensure_array(y0))},
        numerical_result=Y[-1].tolist(),
        arrays=arrays,
        scalars=scalars,
        units={"t": "s", "dt": "s"},
        metadata={"method": "Ralston RK2 (2nd order)", "step_sizes": [dt] * n_steps},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 5. Classic RK4
# ---------------------------------------------------------------------------

def rk4_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0,
    t_span: tuple[float, float],
    dt: float,
) -> PhysicsResult:
    r"""Classic 4th-order Runge-Kutta:
    y_{n+1} = y_n + h/6 * (k1 + 2k2 + 2k3 + k4)
    """
    t_arr = _make_t_array(t_span, dt)
    y = _ensure_array(y0)
    n_steps = len(t_arr) - 1
    dim = len(y)

    Y = np.empty((len(t_arr), dim))
    Y[0] = y

    for i in range(n_steps):
        t_i = t_arr[i]
        h = t_arr[i + 1] - t_arr[i]
        k1 = f(t_i, Y[i])
        k2 = f(t_i + h / 2, Y[i] + (h / 2) * k1)
        k3 = f(t_i + h / 2, Y[i] + (h / 2) * k2)
        k4 = f(t_i + h, Y[i] + h * k3)
        Y[i + 1] = Y[i] + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    arrays: dict = {"t": t_arr.tolist(), "y": Y.tolist()}
    scalars: dict = {"dt": dt, "n_steps": float(n_steps)}

    result = PhysicsResult(
        function_name="rk4_method",
        equation_latex=(
            r"y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)"
        ),
        parameters={"t_span": list(t_span), "dt": dt, "y0": list(_ensure_array(y0))},
        numerical_result=Y[-1].tolist(),
        arrays=arrays,
        scalars=scalars,
        units={"t": "s", "dt": "s"},
        metadata={"method": "Classic RK4 (4th order)", "step_sizes": [dt] * n_steps},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 6. RK45 Adaptive (Dormand-Prince)
# ---------------------------------------------------------------------------

# Dormand-Prince coefficients
_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1]
# 5th-order weights (b)
_DP_B5 = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0]
# 4th-order weights (b*)
_DP_B4 = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]


def _dp_step(f, t, y, h):
    """One Dormand-Prince step; returns (y5, y4, k1)."""
    k = [None] * 7
    k[0] = f(t, y)
    k[1] = f(t + _DP_C[1] * h, y + h * _DP_A[1][0] * k[0])
    k[2] = f(t + _DP_C[2] * h, y + h * (_DP_A[2][0] * k[0] + _DP_A[2][1] * k[1]))
    k[3] = f(t + _DP_C[3] * h,
             y + h * (_DP_A[3][0] * k[0] + _DP_A[3][1] * k[1] + _DP_A[3][2] * k[2]))
    k[4] = f(t + _DP_C[4] * h,
             y + h * (_DP_A[4][0] * k[0] + _DP_A[4][1] * k[1]
                      + _DP_A[4][2] * k[2] + _DP_A[4][3] * k[3]))
    k[5] = f(t + _DP_C[5] * h,
             y + h * (_DP_A[5][0] * k[0] + _DP_A[5][1] * k[1] + _DP_A[5][2] * k[2]
                      + _DP_A[5][3] * k[3] + _DP_A[5][4] * k[4]))
    y5 = y + h * sum(_DP_B5[j] * k[j] for j in range(6))
    k[6] = f(t + _DP_C[6] * h,
             y + h * (_DP_A[6][0] * k[0] + _DP_A[6][2] * k[2] + _DP_A[6][3] * k[3]
                      + _DP_A[6][4] * k[4] + _DP_A[6][5] * k[5]))
    y4 = y + h * sum(_DP_B4[j] * k[j] for j in range(7))
    return y5, y4, k[0]


def rk45_adaptive(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0,
    t_span: tuple[float, float],
    rtol: float = 1e-6,
    atol: float = 1e-9,
    h0: float | None = None,
    hmax: float | None = None,
) -> PhysicsResult:
    """Dormand-Prince RK45 with adaptive step-size control."""
    t0, tf = t_span
    y = _ensure_array(y0)
    dim = len(y)

    h = h0 if h0 is not None else (tf - t0) / 100.0
    if hmax is None:
        hmax = (tf - t0) / 10.0

    t_list = [t0]
    Y_list = [y.copy()]
    h_list: list[float] = []
    err_list: list[float] = []

    t = t0
    SAFETY = 0.9
    EXPONENT = 0.2
    MAX_STEPS = 100_000

    steps = 0
    last_err = 0.0

    while t < tf and steps < MAX_STEPS:
        h = min(h, tf - t, hmax)
        y5, y4, _ = _dp_step(f, t, y, h)

        # Error norm (mixed tolerance)
        sc = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err_norm = float(np.sqrt(np.mean(((y5 - y4) / sc) ** 2)))
        err_list.append(err_norm)
        last_err = err_norm

        if err_norm <= 1.0:
            # Accept step
            t = t + h
            y = y5
            t_list.append(t)
            Y_list.append(y.copy())
            h_list.append(h)
            steps += 1
            # Increase step
            if err_norm == 0.0:
                factor = 5.0
            else:
                factor = min(5.0, SAFETY * err_norm ** (-EXPONENT))
            h = h * factor
        else:
            # Reject step — shrink
            factor = max(0.2, SAFETY * err_norm ** (-EXPONENT))
            h = h * factor

    t_arr = np.array(t_list)
    Y_arr = np.array(Y_list)

    convergence = ConvergenceInfo(
        converged=(t >= tf - 1e-10 * (tf - t0)),
        iterations=steps,
        final_residual=last_err,
        residual_history=err_list,
        tolerance_used=rtol,
        message=f"Dormand-Prince RK45; {steps} accepted steps.",
    )

    arrays: dict = {"t": t_arr.tolist(), "y": Y_arr.tolist()}
    scalars: dict = {
        "n_steps": float(steps),
        "min_h": float(min(h_list)) if h_list else 0.0,
        "max_h": float(max(h_list)) if h_list else 0.0,
        "mean_h": float(np.mean(h_list)) if h_list else 0.0,
    }

    result = PhysicsResult(
        function_name="rk45_adaptive",
        equation_latex=r"y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)\;"
                       r"[\text{Dormand-Prince RK45}]",
        parameters={
            "t_span": list(t_span),
            "rtol": rtol,
            "atol": atol,
            "h0": h0,
            "hmax": hmax,
            "y0": list(_ensure_array(y0)),
        },
        numerical_result=Y_arr[-1].tolist(),
        arrays=arrays,
        scalars=scalars,
        units={"t": "s"},
        convergence=convergence,
        metadata={"method": "Dormand-Prince RK45 (adaptive)", "step_sizes": h_list},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# Internal dispatcher — pick solver by name
# ---------------------------------------------------------------------------

_SOLVERS = {
    "euler": euler_method,
    "heun": heun_method,
    "midpoint": midpoint_method,
    "rk2": rk2_method,
    "rk4": rk4_method,
    "rk45": None,  # handled separately (different signature)
}


def _solve_system(f, y0, t_span, method, dt, rtol=1e-6, atol=1e-9):
    """Dispatch to the right solver and return (t_arr, Y_arr)."""
    if method == "rk45":
        res = rk45_adaptive(f, y0, t_span, rtol=rtol, atol=atol)
        t_arr = np.array(res.arrays["t"])
        Y_arr = np.array(res.arrays["y"])
        return t_arr, Y_arr
    solver = _SOLVERS.get(method)
    if solver is None:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(_SOLVERS)}")
    res = solver(f, y0, t_span, dt)
    t_arr = np.array(res.arrays["t"])
    Y_arr = np.array(res.arrays["y"])
    return t_arr, Y_arr


# ---------------------------------------------------------------------------
# 7. solve_shm — Simple Harmonic Motion
# ---------------------------------------------------------------------------

def solve_shm(
    omega: float = 1.0,
    x0: float = 1.0,
    v0: float = 0.0,
    t_max: float = 10.0,
    method: str = "rk4",
    dt: float = 0.01,
) -> PhysicsResult:
    r"""Solve the simple harmonic oscillator: x'' + omega^2 x = 0.

    System: dx/dt = v,  dv/dt = -omega^2 * x
    Analytical: x(t) = x0*cos(omega*t) + (v0/omega)*sin(omega*t)
    """
    def f(t, y):
        return np.array([y[1], -(omega ** 2) * y[0]])

    y0 = np.array([x0, v0])
    t_span = (0.0, t_max)
    t_arr, Y_arr = _solve_system(f, y0, t_span, method, dt)

    x_num = Y_arr[:, 0]
    v_num = Y_arr[:, 1]

    # Analytical solution
    x_exact = x0 * np.cos(omega * t_arr) + (v0 / omega) * np.sin(omega * t_arr)
    v_exact = -x0 * omega * np.sin(omega * t_arr) + v0 * np.cos(omega * t_arr)

    err = _rel_error(x_num, x_exact)

    # --- Plot ---
    fig, ax = styled_figure(
        title=rf"Simple Harmonic Oscillator ($\omega$ = {omega:.3g} rad/s)", figsize=(9, 5)
    )
    ax.plot(t_arr, x_num, "b-", lw=2, label=f"Numerical ({method.upper()})")
    ax.plot(t_arr, x_exact, "r--", lw=1.5, label="Analytical")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement x(t)")
    ax.legend()
    plot_path = save_figure(fig, "shm.png", subdir="odes")

    # --- CSV ---
    csv_path = save_csv(
        {"t": t_arr, "x_numerical": x_num, "v_numerical": v_num,
         "x_analytical": x_exact, "v_analytical": v_exact},
        "shm.csv",
        subdir="odes",
    )

    result = PhysicsResult(
        function_name="solve_shm",
        equation_latex=r"\ddot{x} + \omega^2 x = 0",
        parameters={"omega": omega, "x0": x0, "v0": v0, "t_max": t_max,
                    "method": method, "dt": dt},
        numerical_result={"x_final": float(x_num[-1]), "v_final": float(v_num[-1])},
        arrays={"t": t_arr.tolist(), "x": x_num.tolist(), "v": v_num.tolist(),
                "x_analytical": x_exact.tolist()},
        scalars={"omega": omega, "period": float(2 * math.pi / omega),
                 "amplitude": float(math.sqrt(x0 ** 2 + (v0 / omega) ** 2))},
        units={"omega": "rad/s", "t": "s", "x": "m", "v": "m/s", "period": "s"},
        analytical_value={"x": x_exact.tolist()},
        error_vs_analytical=err,
        assumptions=[
            "Linear restoring force",
            "No damping",
            "No driving force",
        ],
        plot_path=plot_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 8. solve_pendulum
# ---------------------------------------------------------------------------

def solve_pendulum(
    length: float = 1.0,
    theta0: float = 0.3,
    omega0: float = 0.0,
    t_max: float = 10.0,
    method: str = "rk4",
    dt: float = 0.01,
    small_angle: bool = False,
) -> PhysicsResult:
    r"""Solve the nonlinear pendulum: theta'' = -(g/L)*sin(theta).

    With small_angle=True uses the linearized equation theta'' = -(g/L)*theta
    and compares against the analytical small-angle solution.
    """
    g = 9.81  # m/s^2

    if small_angle:
        def f(t, y):
            return np.array([y[1], -(g / length) * y[0]])
    else:
        def f(t, y):
            return np.array([y[1], -(g / length) * math.sin(y[0])])

    y0 = np.array([theta0, omega0])
    t_span = (0.0, t_max)
    t_arr, Y_arr = _solve_system(f, y0, t_span, method, dt)

    theta_num = Y_arr[:, 0]
    dtheta_num = Y_arr[:, 1]

    omega_nat = math.sqrt(g / length)

    assumptions: list[str] = ["Rigid massless rod", "No air resistance", "Point mass bob"]
    err: float | None = None
    theta_exact: np.ndarray | None = None

    if small_angle:
        # Analytical solution for linearized pendulum
        theta_exact = (
            theta0 * np.cos(omega_nat * t_arr)
            + (omega0 / omega_nat) * np.sin(omega_nat * t_arr)
        )
        err = _rel_error(theta_num, theta_exact)
        assumptions.append(
            "Small-angle approximation: sin(theta) ≈ theta (valid for theta_0 < 15°)"
        )

    # Energy conservation check (always with full nonlinear equation for reference)
    # E = (1/2)*m*L^2*dtheta^2 + m*g*L*(1 - cos(theta)); set m=1, L=length
    E_arr = (0.5 * length ** 2 * dtheta_num ** 2
             + g * length * (1.0 - np.cos(theta_num)))
    E0 = float(E_arr[0])
    energy_drift = float(np.max(np.abs(E_arr - E0)) / (abs(E0) + 1e-30))

    # --- Plot: theta(t) + phase portrait ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        rf"Pendulum (L={length:.2g} m, $\theta_0$={theta0:.3g} rad"
        + (", small-angle" if small_angle else "") + ")"
    )
    ax1, ax2 = axes

    ax1.plot(t_arr, theta_num, "b-", lw=2, label=f"Numerical ({method.upper()})")
    if theta_exact is not None:
        ax1.plot(t_arr, theta_exact, "r--", lw=1.5, label="Analytical (small-angle)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(r"$\theta$ (rad)")
    ax1.grid(True, alpha=0.35)
    ax1.legend()

    ax2.plot(theta_num, dtheta_num, "b-", lw=1.5)
    ax2.set_xlabel(r"$\theta$ (rad)")
    ax2.set_ylabel(r"$\dot{\theta}$ (rad/s)")
    ax2.set_title("Phase Portrait")
    ax2.grid(True, alpha=0.35)

    fig.tight_layout()
    plot_path = save_figure(fig, "pendulum.png", subdir="odes")

    csv_data: dict = {"t": t_arr, "theta": theta_num, "dtheta_dt": dtheta_num,
                      "energy": E_arr}
    if theta_exact is not None:
        csv_data["theta_analytical"] = theta_exact
    csv_path = save_csv(csv_data, "pendulum.csv", subdir="odes")

    eq_latex = (
        r"\ddot{\theta} = -\frac{g}{L}\theta"
        if small_angle else
        r"\ddot{\theta} = -\frac{g}{L}\sin\theta"
    )

    result = PhysicsResult(
        function_name="solve_pendulum",
        equation_latex=eq_latex,
        parameters={
            "length": length, "theta0": theta0, "omega0": omega0,
            "t_max": t_max, "method": method, "dt": dt, "small_angle": small_angle,
        },
        numerical_result={
            "theta_final": float(theta_num[-1]),
            "dtheta_final": float(dtheta_num[-1]),
        },
        arrays={
            "t": t_arr.tolist(),
            "theta": theta_num.tolist(),
            "dtheta": dtheta_num.tolist(),
            "energy": E_arr.tolist(),
        },
        scalars={
            "omega_natural": omega_nat,
            "period_small_angle": float(2 * math.pi / omega_nat),
            "energy_drift": energy_drift,
            "g": g,
        },
        units={"length": "m", "theta0": "rad", "omega0": "rad/s",
               "t": "s", "omega_natural": "rad/s", "period_small_angle": "s"},
        analytical_value=({"theta": theta_exact.tolist()} if theta_exact is not None else None),
        error_vs_analytical=err,
        assumptions=assumptions,
        plot_path=plot_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 9. solve_radioactive_decay
# ---------------------------------------------------------------------------

def solve_radioactive_decay(
    N0: float = 1000.0,
    lambda_: float = 0.1,
    t_max: float = 50.0,
    method: str = "rk4",
    dt: float = 0.1,
) -> PhysicsResult:
    r"""Solve radioactive decay: dN/dt = -lambda * N.

    Analytical: N(t) = N0 * exp(-lambda * t)
    Half-life:  t_{1/2} = ln(2) / lambda
    """
    def f(t, y):
        return np.array([-lambda_ * y[0]])

    y0 = np.array([N0])
    t_span = (0.0, t_max)
    t_arr, Y_arr = _solve_system(f, y0, t_span, method, dt)

    N_num = Y_arr[:, 0]
    N_exact = N0 * np.exp(-lambda_ * t_arr)
    err = _rel_error(N_num, N_exact)
    half_life = math.log(2) / lambda_

    # --- Plot (semi-log scale) ---
    fig, ax = styled_figure(
        title=rf"Radioactive Decay ($\lambda$ = {lambda_:.3g} s$^{{-1}}$)", figsize=(9, 5)
    )
    ax.semilogy(t_arr, N_num, "b-", lw=2, label=f"Numerical ({method.upper()})")
    ax.semilogy(t_arr, N_exact, "r--", lw=1.5, label="Analytical")
    ax.axvline(half_life, color="gray", ls=":", lw=1.5,
               label=rf"$t_{{1/2}}$ = {half_life:.3g} s")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("N(t) (atoms)")
    ax.legend()
    plot_path = save_figure(fig, "radioactive_decay.png", subdir="odes")

    csv_path = save_csv(
        {"t": t_arr, "N_numerical": N_num, "N_analytical": N_exact},
        "radioactive_decay.csv",
        subdir="odes",
    )

    result = PhysicsResult(
        function_name="solve_radioactive_decay",
        equation_latex=r"\frac{dN}{dt} = -\lambda N",
        parameters={"N0": N0, "lambda_": lambda_, "t_max": t_max,
                    "method": method, "dt": dt},
        numerical_result={"N_final": float(N_num[-1])},
        arrays={"t": t_arr.tolist(), "N": N_num.tolist(),
                "N_analytical": N_exact.tolist()},
        scalars={"half_life": half_life, "lambda_": lambda_, "N0": N0},
        units={"t": "s", "N": "atoms", "half_life": "s", "lambda_": "1/s"},
        analytical_value={"N": N_exact.tolist()},
        error_vs_analytical=err,
        assumptions=[
            "Constant decay rate (not state-dependent beyond N)",
            "Continuous-limit approximation of discrete decay events",
        ],
        plot_path=plot_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 10. solve_logistic
# ---------------------------------------------------------------------------

def solve_logistic(
    r: float = 0.5,
    K: float = 1000.0,
    P0: float = 10.0,
    t_max: float = 30.0,
    method: str = "rk4",
    dt: float = 0.1,
) -> PhysicsResult:
    r"""Solve the logistic growth equation: dP/dt = r*P*(1 - P/K).

    Analytical: P(t) = K / (1 + ((K - P0)/P0) * exp(-r*t))
    """
    def f(t, y):
        return np.array([r * y[0] * (1.0 - y[0] / K)])

    y0 = np.array([P0])
    t_span = (0.0, t_max)
    t_arr, Y_arr = _solve_system(f, y0, t_span, method, dt)

    P_num = Y_arr[:, 0]
    P_exact = K / (1.0 + ((K - P0) / P0) * np.exp(-r * t_arr))
    err = _rel_error(P_num, P_exact)

    # --- Plot ---
    fig, ax = styled_figure(
        title=rf"Logistic Growth (r={r:.3g}, K={K:.4g})", figsize=(9, 5)
    )
    ax.plot(t_arr, P_num, "b-", lw=2, label=f"Numerical ({method.upper()})")
    ax.plot(t_arr, P_exact, "r--", lw=1.5, label="Analytical")
    ax.axhline(K, color="gray", ls=":", lw=1.5, label=f"Carrying capacity K={K:.4g}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Population P(t)")
    ax.legend()
    plot_path = save_figure(fig, "logistic.png", subdir="odes")

    csv_path = save_csv(
        {"t": t_arr, "P_numerical": P_num, "P_analytical": P_exact},
        "logistic.csv",
        subdir="odes",
    )

    result = PhysicsResult(
        function_name="solve_logistic",
        equation_latex=r"\frac{dP}{dt} = rP\!\left(1 - \frac{P}{K}\right)",
        parameters={"r": r, "K": K, "P0": P0, "t_max": t_max,
                    "method": method, "dt": dt},
        numerical_result={"P_final": float(P_num[-1])},
        arrays={"t": t_arr.tolist(), "P": P_num.tolist(),
                "P_analytical": P_exact.tolist()},
        scalars={"r": r, "K": K, "P0": P0},
        units={"t": "s", "r": "1/s", "K": "individuals", "P0": "individuals"},
        analytical_value={"P": P_exact.tolist()},
        error_vs_analytical=err,
        assumptions=[
            "Continuous-time model (not discrete-generation)",
            "Closed population (no immigration or emigration)",
            "Homogeneous environment",
        ],
        plot_path=plot_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# TOOL_REGISTRY — register all 10 functions
# ---------------------------------------------------------------------------

register(
    name="euler_method",
    description=(
        "Forward Euler method for systems of ODEs dy/dt = f(t, y); "
        "1st-order, O(h) global error."
    ),
    equation=r"y_{n+1} = y_n + h \cdot f(t_n,\, y_n)",
    category="numerical_methods/ode_solvers",
    parameters={
        "f": {"type": "callable", "description": "RHS function f(t, y) -> ndarray"},
        "y0": {"type": "array", "description": "Initial state vector"},
        "t_span": {"type": "array", "description": "Integration interval [t0, tf]",
                   "unit": "s"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.01,
               "min": 1e-10, "unit": "s"},
    },
    returns="arrays['t','y'], scalars['dt','n_steps','max_lte'], error_estimate",
    fn=euler_method,
)

register(
    name="heun_method",
    description=(
        "Heun's method (Improved Euler / RK2-Heun) for systems of ODEs; "
        "2nd-order, O(h²) global error."
    ),
    equation=(
        r"y_{n+1} = y_n + \frac{h}{2}\bigl[f(t_n,y_n) + f(t_n+h,\tilde{y})\bigr]"
    ),
    category="numerical_methods/ode_solvers",
    parameters={
        "f": {"type": "callable", "description": "RHS function f(t, y) -> ndarray"},
        "y0": {"type": "array", "description": "Initial state vector"},
        "t_span": {"type": "array", "description": "Integration interval [t0, tf]",
                   "unit": "s"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.01,
               "min": 1e-10, "unit": "s"},
    },
    returns="arrays['t','y'], scalars['dt','n_steps']",
    fn=heun_method,
)

register(
    name="midpoint_method",
    description=(
        "Explicit midpoint method (modified Euler) for systems of ODEs; "
        "2nd-order, O(h²) global error."
    ),
    equation=(
        r"y_{n+1} = y_n + h\,f\!\left(t_n+\tfrac{h}{2},\;y_n+\tfrac{h}{2}k_1\right)"
    ),
    category="numerical_methods/ode_solvers",
    parameters={
        "f": {"type": "callable", "description": "RHS function f(t, y) -> ndarray"},
        "y0": {"type": "array", "description": "Initial state vector"},
        "t_span": {"type": "array", "description": "Integration interval [t0, tf]",
                   "unit": "s"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.01,
               "min": 1e-10, "unit": "s"},
    },
    returns="arrays['t','y'], scalars['dt','n_steps']",
    fn=midpoint_method,
)

register(
    name="rk2_method",
    description=(
        "Ralston's 2nd-order Runge-Kutta method for systems of ODEs; "
        "O(h²) global error with minimised truncation error constant."
    ),
    equation=(
        r"y_{n+1} = y_n + h\!\left(\frac{k_1}{4} + \frac{3k_2}{4}\right)"
    ),
    category="numerical_methods/ode_solvers",
    parameters={
        "f": {"type": "callable", "description": "RHS function f(t, y) -> ndarray"},
        "y0": {"type": "array", "description": "Initial state vector"},
        "t_span": {"type": "array", "description": "Integration interval [t0, tf]",
                   "unit": "s"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.01,
               "min": 1e-10, "unit": "s"},
    },
    returns="arrays['t','y'], scalars['dt','n_steps']",
    fn=rk2_method,
)

register(
    name="rk4_method",
    description=(
        "Classic 4th-order Runge-Kutta method for systems of ODEs; "
        "O(h⁴) global error, excellent accuracy/cost balance."
    ),
    equation=r"y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)",
    category="numerical_methods/ode_solvers",
    parameters={
        "f": {"type": "callable", "description": "RHS function f(t, y) -> ndarray"},
        "y0": {"type": "array", "description": "Initial state vector"},
        "t_span": {"type": "array", "description": "Integration interval [t0, tf]",
                   "unit": "s"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.01,
               "min": 1e-10, "unit": "s"},
    },
    returns="arrays['t','y'], scalars['dt','n_steps']",
    fn=rk4_method,
)

register(
    name="rk45_adaptive",
    description=(
        "Dormand-Prince RK45 adaptive step-size integrator; "
        "5th-order accurate with embedded 4th-order error estimate."
    ),
    equation=r"\text{Dormand-Prince RK45 (adaptive step)}",
    category="numerical_methods/ode_solvers",
    parameters={
        "f": {"type": "callable", "description": "RHS function f(t, y) -> ndarray"},
        "y0": {"type": "array", "description": "Initial state vector"},
        "t_span": {"type": "array", "description": "Integration interval [t0, tf]",
                   "unit": "s"},
        "rtol": {"type": "float", "description": "Relative tolerance",
                 "default": 1e-6, "min": 1e-14},
        "atol": {"type": "float", "description": "Absolute tolerance",
                 "default": 1e-9, "min": 1e-14},
        "h0": {"type": "float", "description": "Initial step size (None = auto)",
               "default": None, "unit": "s"},
        "hmax": {"type": "float", "description": "Maximum step size (None = span/10)",
                 "default": None, "unit": "s"},
    },
    returns="arrays['t','y'], scalars['n_steps','min_h','max_h','mean_h'], convergence",
    fn=rk45_adaptive,
)

register(
    name="solve_shm",
    description=(
        "Solve the simple harmonic oscillator with the chosen ODE method; "
        "compares against analytical solution and reports relative error."
    ),
    equation=r"\ddot{x} + \omega^2 x = 0",
    category="numerical_methods/ode_solvers",
    parameters={
        "omega": {"type": "float", "description": "Angular frequency", "default": 1.0,
                  "min": 1e-6, "unit": "rad/s"},
        "x0": {"type": "float", "description": "Initial displacement", "default": 1.0,
               "unit": "m"},
        "v0": {"type": "float", "description": "Initial velocity", "default": 0.0,
               "unit": "m/s"},
        "t_max": {"type": "float", "description": "Integration end time", "default": 10.0,
                  "min": 1e-3, "unit": "s"},
        "method": {"type": "str", "description": "ODE solver name",
                   "default": "rk4"},
        "dt": {"type": "float", "description": "Fixed time step (ignored for rk45)",
               "default": 0.01, "min": 1e-10, "unit": "s"},
    },
    returns=(
        "arrays['t','x','v','x_analytical'], scalars['omega','period','amplitude'], "
        "error_vs_analytical, plot_path, csv_path"
    ),
    fn=solve_shm,
)

register(
    name="solve_pendulum",
    description=(
        "Solve the nonlinear (or linearised) pendulum ODE; produces phase portrait. "
        "With small_angle=True compares to analytical and reports relative error."
    ),
    equation=r"\ddot{\theta} = -\frac{g}{L}\sin\theta",
    category="numerical_methods/ode_solvers",
    parameters={
        "length": {"type": "float", "description": "Pendulum length", "default": 1.0,
                   "min": 1e-3, "unit": "m"},
        "theta0": {"type": "float", "description": "Initial angle", "default": 0.3,
                   "unit": "rad"},
        "omega0": {"type": "float", "description": "Initial angular velocity",
                   "default": 0.0, "unit": "rad/s"},
        "t_max": {"type": "float", "description": "Integration end time", "default": 10.0,
                  "min": 1e-3, "unit": "s"},
        "method": {"type": "str", "description": "ODE solver name", "default": "rk4"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.01,
               "min": 1e-10, "unit": "s"},
        "small_angle": {"type": "bool",
                        "description": "Use linearised equation sin(theta)≈theta",
                        "default": False},
    },
    returns=(
        "arrays['t','theta','dtheta','energy'], scalars['omega_natural','period_small_angle',"
        "'energy_drift'], error_vs_analytical (small_angle only), plot_path, csv_path"
    ),
    fn=solve_pendulum,
)

register(
    name="solve_radioactive_decay",
    description=(
        "Solve first-order radioactive decay dN/dt = -lambda*N; "
        "compares against analytical exponential and reports relative error."
    ),
    equation=r"\frac{dN}{dt} = -\lambda N",
    category="numerical_methods/ode_solvers",
    parameters={
        "N0": {"type": "float", "description": "Initial number of atoms", "default": 1000.0,
               "min": 0.0},
        "lambda_": {"type": "float", "description": "Decay constant", "default": 0.1,
                    "min": 1e-10, "unit": "1/s"},
        "t_max": {"type": "float", "description": "Integration end time", "default": 50.0,
                  "min": 1e-3, "unit": "s"},
        "method": {"type": "str", "description": "ODE solver name", "default": "rk4"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.1,
               "min": 1e-10, "unit": "s"},
    },
    returns=(
        "arrays['t','N','N_analytical'], scalars['half_life','lambda_','N0'], "
        "error_vs_analytical, plot_path, csv_path"
    ),
    fn=solve_radioactive_decay,
)

register(
    name="solve_logistic",
    description=(
        "Solve the logistic growth equation dP/dt = rP(1-P/K); "
        "compares against analytical solution and reports relative error."
    ),
    equation=r"\frac{dP}{dt} = rP\!\left(1 - \frac{P}{K}\right)",
    category="numerical_methods/ode_solvers",
    parameters={
        "r": {"type": "float", "description": "Intrinsic growth rate", "default": 0.5,
              "min": 1e-6, "unit": "1/s"},
        "K": {"type": "float", "description": "Carrying capacity", "default": 1000.0,
              "min": 1.0},
        "P0": {"type": "float", "description": "Initial population", "default": 10.0,
               "min": 1e-6},
        "t_max": {"type": "float", "description": "Integration end time", "default": 30.0,
                  "min": 1e-3, "unit": "s"},
        "method": {"type": "str", "description": "ODE solver name", "default": "rk4"},
        "dt": {"type": "float", "description": "Fixed time step", "default": 0.1,
               "min": 1e-10, "unit": "s"},
    },
    returns=(
        "arrays['t','P','P_analytical'], scalars['r','K','P0'], "
        "error_vs_analytical, plot_path, csv_path"
    ),
    fn=solve_logistic,
)
