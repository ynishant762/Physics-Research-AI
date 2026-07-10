"""
PDE Solvers — physics_engine.simulations.waves_pde
====================================================

Finite-difference solvers for classical PDEs:

    solve_wave_equation_fd  — 1D wave equation (hyperbolic)
    solve_heat_equation_fd  — 1D heat / diffusion equation (parabolic)
    solve_poisson_1d        — 1D Poisson equation (elliptic, direct solve)
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from typing import Any

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, save_csv, styled_figure, get_output_dir
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _color_gradient(n: int):
    """Return n colours ramping from blue to red."""
    cmap = plt.cm.cool
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def _save_animation(frames: list[np.ndarray], x: np.ndarray,
                    filename: str, subdir: str = "",
                    y_label: str = "u", title: str = "",
                    y_lim: tuple | None = None) -> str:
    """Save a GIF animation of 1-D field snapshots."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(x[0], x[-1])
    if y_lim:
        ax.set_ylim(*y_lim)
    else:
        all_vals = np.concatenate(frames)
        pad = 0.1 * (all_vals.max() - all_vals.min()) + 1e-12
        ax.set_ylim(all_vals.min() - pad, all_vals.max() + pad)
    ax.set_xlabel("x")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    line, = ax.plot([], [], lw=2, color="steelblue")

    def _init():
        line.set_data([], [])
        return (line,)

    def _update(frame_idx):
        line.set_data(x, frames[frame_idx])
        return (line,)

    ani = FuncAnimation(fig, _update, frames=len(frames),
                        init_func=_init, blit=True, interval=80)
    out_dir = get_output_dir(subdir)
    path = out_dir / filename
    writer = PillowWriter(fps=12)
    ani.save(str(path), writer=writer)
    plt.close(fig)
    return str(path)


# ===========================================================================
# 1. 1-D Wave Equation  ∂²u/∂t² = c² ∂²u/∂x²
# ===========================================================================

def solve_wave_equation_fd(
    length: float = 1.0,
    c: float = 1.0,
    t_max: float = 2.0,
    n_x: int = 100,
    boundary: str = "fixed",
    ic_type: str = "gaussian",
    ic_params: dict | None = None,
    n_snapshots: int = 5,
) -> PhysicsResult:
    """Solve the 1-D wave equation via explicit finite differences (FTCS).

    Parameters
    ----------
    length      : domain length L
    c           : wave speed
    t_max       : final simulation time
    n_x         : number of spatial grid points
    boundary    : 'fixed' | 'free' | 'periodic'
    ic_type     : 'gaussian' | 'sine' | 'plucked_string'
    ic_params   : dict of IC parameters (sigma, n, x0 etc.)
    n_snapshots : number of time snapshots saved
    """
    if ic_params is None:
        ic_params = {}

    # --- Grid ---
    x = np.linspace(0.0, length, n_x)
    dx = length / (n_x - 1)

    # Courant number r <= 0.9 (choose dt automatically)
    r = 0.9
    dt = r * dx / c
    n_t = max(2, int(np.ceil(t_max / dt)))
    dt = t_max / n_t          # recompute so we land exactly at t_max
    r = c * dt / dx           # actual Courant number

    stable = bool(r <= 1.0)

    # --- Initial conditions ---
    L = length
    u = np.zeros(n_x)        # u at t=0
    u_old = np.zeros(n_x)    # u at t=-dt (used for first step)

    if ic_type == "gaussian":
        sigma = ic_params.get("sigma", 0.1)
        u = np.exp(-((x - L / 2) ** 2) / (2 * sigma ** 2))
    elif ic_type == "sine":
        n_mode = int(ic_params.get("n", 1))
        u = np.sin(n_mode * np.pi * x / L)
    elif ic_type == "plucked_string":
        x0 = ic_params.get("x0", L / 3)
        for i, xi in enumerate(x):
            if xi < x0:
                u[i] = xi / x0
            else:
                u[i] = (L - xi) / (L - x0)
    else:
        raise ValueError(f"Unknown ic_type: {ic_type!r}")

    # For zero initial velocity (ut=0), the standard 2nd-order start is:
    # u_old = u - dt*ut + ... => u_old = u (since ut=0)
    # First step: u_new[i] = u[i] + 0.5*r²*(u[i+1]-2u[i]+u[i-1])
    # We implement this via u_old = u, and use the same update formula
    # with u_new = 2*u - u_old + r²*(laplacian) which gives
    # u_new = u + r²*(laplacian) on first step — correct for ut=0.
    u_old = u.copy()

    def _apply_bc(arr: np.ndarray) -> np.ndarray:
        if boundary == "fixed":
            arr[0] = 0.0
            arr[-1] = 0.0
        elif boundary == "free":
            arr[0] = arr[1]
            arr[-1] = arr[-2]
        elif boundary == "periodic":
            arr[0] = arr[-2]   # u[0] = u[N-2]
            arr[-1] = arr[1]   # u[N-1] = u[1]
        return arr

    u = _apply_bc(u)
    u_old = _apply_bc(u_old)

    # --- Snapshot bookkeeping ---
    snap_indices = np.linspace(0, n_t, n_snapshots, dtype=int)
    snap_indices = np.clip(snap_indices, 0, n_t)
    snapshot_set = set(snap_indices.tolist())

    t_snapshots: list[float] = []
    u_snapshots: list[np.ndarray] = []

    # --- Time loop ---
    r2 = r ** 2
    u_cur = u.copy()
    u_prv = u_old.copy()

    # store snapshot at t=0 if index 0 is in set
    t = 0.0
    if 0 in snapshot_set:
        t_snapshots.append(t)
        u_snapshots.append(u_cur.copy())
        snapshot_set.discard(0)

    for step in range(1, n_t + 1):
        u_new = np.empty(n_x)
        # interior
        u_new[1:-1] = (2 * u_cur[1:-1] - u_prv[1:-1]
                       + r2 * (u_cur[2:] - 2 * u_cur[1:-1] + u_cur[:-2]))
        # boundaries (edge rows)
        u_new[0] = 0.0
        u_new[-1] = 0.0
        u_new = _apply_bc(u_new)

        t = step * dt
        u_prv, u_cur = u_cur, u_new

        if step in snapshot_set:
            t_snapshots.append(t)
            u_snapshots.append(u_cur.copy())
            snapshot_set.discard(step)

    # Ensure we have exactly n_snapshots (pad if needed)
    while len(t_snapshots) < n_snapshots:
        t_snapshots.append(t)
        u_snapshots.append(u_cur.copy())

    # --- Analytical comparison (sine IC, fixed BC only) ---
    error_vs_analytical = None
    if ic_type == "sine" and boundary == "fixed":
        n_mode = int(ic_params.get("n", 1))
        t_final = t_snapshots[-1]
        u_analytical_final = np.sin(n_mode * np.pi * x / L) * np.cos(n_mode * np.pi * c * t_final / L)
        u_analytical_init = np.sin(n_mode * np.pi * x / L)
        denom = np.max(np.abs(u_analytical_init))
        if denom > 0:
            error_vs_analytical = float(
                np.max(np.abs(u_snapshots[-1] - u_analytical_final)) / denom
            )

    # --- Plot: n_snapshots curves on one plot ---
    fig, ax = styled_figure(
        title=f"1-D Wave Equation  (c={c}, boundary='{boundary}', IC='{ic_type}')"
    )
    colors = _color_gradient(len(t_snapshots))
    for i, (ti, ui) in enumerate(zip(t_snapshots, u_snapshots)):
        ax.plot(x, ui, color=colors[i], label=f"t={ti:.3f}", lw=1.5)
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.legend(fontsize=7, loc="upper right")
    plot_path = save_figure(fig, "wave_equation_snapshots.png", subdir="waves_pde")

    # --- Animation (40 frames) ---
    n_anim = 40
    anim_step_indices = np.linspace(0, n_t, n_anim, dtype=int)
    # Re-run to collect animation frames
    anim_frames: list[np.ndarray] = []
    u_cur2 = u_old.copy()   # restart: t=0 state
    # Rebuild initial state
    u0 = np.zeros(n_x)
    if ic_type == "gaussian":
        sigma = ic_params.get("sigma", 0.1)
        u0 = np.exp(-((x - L / 2) ** 2) / (2 * sigma ** 2))
    elif ic_type == "sine":
        n_mode = int(ic_params.get("n", 1))
        u0 = np.sin(n_mode * np.pi * x / L)
    elif ic_type == "plucked_string":
        x0_val = ic_params.get("x0", L / 3)
        for i, xi in enumerate(x):
            if xi < x0_val:
                u0[i] = xi / x0_val
            else:
                u0[i] = (L - xi) / (L - x0_val)
    u0 = _apply_bc(u0)
    u_cur2 = u0.copy()
    u_prv2 = u0.copy()
    anim_set = set(anim_step_indices.tolist())
    if 0 in anim_set:
        anim_frames.append(u_cur2.copy())
        anim_set.discard(0)
    for step in range(1, n_t + 1):
        u_new2 = np.empty(n_x)
        u_new2[1:-1] = (2 * u_cur2[1:-1] - u_prv2[1:-1]
                        + r2 * (u_cur2[2:] - 2 * u_cur2[1:-1] + u_cur2[:-2]))
        u_new2[0] = 0.0
        u_new2[-1] = 0.0
        u_new2 = _apply_bc(u_new2)
        u_prv2, u_cur2 = u_cur2, u_new2
        if step in anim_set:
            anim_frames.append(u_cur2.copy())
            anim_set.discard(step)
    while len(anim_frames) < n_anim:
        anim_frames.append(u_cur2.copy())

    all_u = np.concatenate(anim_frames)
    pad = 0.15 * (all_u.max() - all_u.min()) + 0.1
    anim_path = _save_animation(
        anim_frames, x,
        filename="wave_equation.gif",
        subdir="waves_pde",
        y_label="u(x,t)",
        title="Wave Equation Evolution",
        y_lim=(all_u.min() - pad, all_u.max() + pad),
    )

    # --- CSV ---
    csv_data: dict[str, Any] = {"x": x.tolist()}
    for i, (ti, ui) in enumerate(zip(t_snapshots, u_snapshots)):
        csv_data[f"u_t{ti:.4f}"] = ui.tolist()
    csv_path = save_csv(csv_data, "wave_equation.csv", subdir="waves_pde")

    # --- Assemble result ---
    u_snapshots_flat = np.concatenate(u_snapshots).tolist()
    assumptions = [
        "1D wave equation",
        "Linear waves",
        "No damping or dispersion",
        f"Courant number = {r:.3f} {'(stable)' if stable else '(UNSTABLE!)'}",
    ]

    result = PhysicsResult(
        function_name="solve_wave_equation_fd",
        equation_latex=r"\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}",
        parameters={
            "length": length, "c": c, "t_max": t_max,
            "n_x": n_x, "boundary": boundary,
            "ic_type": ic_type, "ic_params": ic_params,
            "n_snapshots": n_snapshots,
        },
        numerical_result={
            "courant_number": float(r),
            "stable": stable,
            "n_time_steps": n_t,
        },
        arrays={
            "x": x.tolist(),
            "t_snapshots": [float(t) for t in t_snapshots],
            "u_snapshots": u_snapshots_flat,
        },
        scalars={
            "courant_number": float(r),
            "stable": float(stable),
            "wave_speed": float(c),
        },
        units={"x": "m", "t": "s", "u": "a.u.", "c": "m/s"},
        error_vs_analytical=error_vs_analytical,
        assumptions=assumptions,
        plot_path=plot_path,
        animation_path=anim_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# Register
register(
    name="solve_wave_equation_fd",
    description=(
        "Solve the 1-D wave equation ∂²u/∂t² = c²∂²u/∂x² with explicit "
        "finite differences (FTCS). Supports fixed, free, and periodic BCs "
        "and Gaussian, sine, and plucked-string initial conditions."
    ),
    equation=r"\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}",
    category="simulations/pde",
    parameters={
        "length":      {"type": "float",  "default": 1.0,       "description": "Domain length L"},
        "c":           {"type": "float",  "default": 1.0,       "description": "Wave speed"},
        "t_max":       {"type": "float",  "default": 2.0,       "description": "Final time"},
        "n_x":         {"type": "int",    "default": 100,       "description": "Spatial grid points"},
        "boundary":    {"type": "str",    "default": "fixed",   "description": "'fixed'|'free'|'periodic'"},
        "ic_type":     {"type": "str",    "default": "gaussian","description": "'gaussian'|'sine'|'plucked_string'"},
        "ic_params":   {"type": "dict",   "default": None,      "description": "IC parameters (sigma, n, x0)"},
        "n_snapshots": {"type": "int",    "default": 5,         "description": "Number of time snapshots"},
    },
    returns=(
        "arrays: x, t_snapshots, u_snapshots (flattened). "
        "scalars: courant_number, stable, wave_speed. "
        "plot, animation (GIF), CSV."
    ),
    fn=solve_wave_equation_fd,
)


# ===========================================================================
# 2. 1-D Heat Equation  ∂T/∂t = α ∂²T/∂x²
# ===========================================================================

def solve_heat_equation_fd(
    length: float = 1.0,
    alpha: float = 1e-4,
    t_max: float = 1.0,
    n_x: int = 100,
    T_left: float = 0.0,
    T_right: float = 100.0,
    T_initial: list | None = None,
    bc_type: str = "dirichlet",
    n_snapshots: int = 5,
    method: str = "ftcs",
) -> PhysicsResult:
    """Solve the 1-D heat (diffusion) equation via FTCS or Crank-Nicolson.

    Parameters
    ----------
    length      : domain length
    alpha       : thermal diffusivity
    t_max       : final time
    n_x         : spatial grid points
    T_left      : left boundary temperature (Dirichlet)
    T_right     : right boundary temperature (Dirichlet)
    T_initial   : optional initial temperature profile (list, interpolated to grid)
    bc_type     : 'dirichlet' | 'neumann' | 'mixed'
    n_snapshots : snapshots to store
    method      : 'ftcs' | 'cn'  (Crank-Nicolson)
    """
    x = np.linspace(0.0, length, n_x)
    dx = length / (n_x - 1)
    L = length

    # --- Choose dt for stability ---
    if method == "ftcs":
        r_heat = 0.45                            # < 0.5 for stability
        dt = r_heat * dx ** 2 / alpha
    else:  # Crank-Nicolson is unconditionally stable — use a larger dt
        r_heat = 5.0
        dt = r_heat * dx ** 2 / alpha

    n_t = max(2, int(np.ceil(t_max / dt)))
    dt = t_max / n_t
    r_heat = alpha * dt / dx ** 2
    stable = bool(r_heat <= 0.5)

    # --- Initial condition ---
    if T_initial is not None:
        T_init_arr = np.interp(x, np.linspace(0, L, len(T_initial)), T_initial)
    else:
        T_init_arr = T_left + (T_right - T_left) * x / L

    T = T_init_arr.copy()

    def _apply_bc_heat(arr: np.ndarray) -> np.ndarray:
        if bc_type == "dirichlet":
            arr[0] = T_left
            arr[-1] = T_right
        elif bc_type == "neumann":
            arr[0] = arr[1]
            arr[-1] = arr[-2]
        elif bc_type == "mixed":
            arr[0] = T_left      # Dirichlet left
            arr[-1] = arr[-2]    # Neumann right
        return arr

    T = _apply_bc_heat(T)

    # --- Snapshot bookkeeping ---
    snap_indices = np.linspace(0, n_t, n_snapshots, dtype=int)
    snap_indices = np.clip(snap_indices, 0, n_t)
    snapshot_set = set(snap_indices.tolist())

    t_snapshots: list[float] = []
    T_snapshots: list[np.ndarray] = []

    t = 0.0
    if 0 in snapshot_set:
        t_snapshots.append(t)
        T_snapshots.append(T.copy())
        snapshot_set.discard(0)

    # --- Time integration ---
    if method == "ftcs":
        for step in range(1, n_t + 1):
            T_new = T.copy()
            T_new[1:-1] = T[1:-1] + r_heat * (T[2:] - 2 * T[1:-1] + T[:-2])
            T_new = _apply_bc_heat(T_new)
            T = T_new
            t = step * dt
            if step in snapshot_set:
                t_snapshots.append(t)
                T_snapshots.append(T.copy())
                snapshot_set.discard(step)

    elif method == "cn":
        # Crank-Nicolson: build tridiagonal system
        # (I - r/2 * D²) T_new = (I + r/2 * D²) T_old
        s = r_heat / 2.0
        n_int = n_x - 2  # interior points

        # Lower, main, upper diagonals for LHS
        a_diag = -s * np.ones(n_int)       # sub-diagonal
        b_diag = (1 + 2 * s) * np.ones(n_int)  # main diagonal
        c_diag = -s * np.ones(n_int)       # super-diagonal

        # Build full matrix (small enough for dense solve)
        A = np.diag(b_diag) + np.diag(a_diag[1:], -1) + np.diag(c_diag[:-1], 1)

        for step in range(1, n_t + 1):
            # RHS: explicit part
            rhs = np.zeros(n_int)
            rhs[1:-1] = (s * T[:-2][1:-1]
                         + (1 - 2 * s) * T[1:-1][1:-1]
                         + s * T[2:][1:-1])
            rhs[0] = s * T[0] + (1 - 2 * s) * T[1] + s * T[2]
            rhs[-1] = s * T[-3] + (1 - 2 * s) * T[-2] + s * T[-1]

            # Account for boundary contributions on LHS
            if bc_type == "dirichlet":
                rhs[0] += s * T_left
                rhs[-1] += s * T_right
            # Solve
            T_int = np.linalg.solve(A, rhs)
            T_new = np.empty(n_x)
            T_new[1:-1] = T_int
            T_new = _apply_bc_heat(T_new)
            T = T_new
            t = step * dt
            if step in snapshot_set:
                t_snapshots.append(t)
                T_snapshots.append(T.copy())
                snapshot_set.discard(step)
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'ftcs' or 'cn'.")

    # Ensure we have n_snapshots
    while len(t_snapshots) < n_snapshots:
        t_snapshots.append(t)
        T_snapshots.append(T.copy())

    # --- Analytical steady state (Dirichlet) ---
    T_ss = T_left + (T_right - T_left) * x / L
    convergence_to_steady = float(np.max(np.abs(T_snapshots[-1] - T_ss)))

    # --- Plot ---
    fig, ax = styled_figure(
        title=f"1-D Heat Equation  (α={alpha}, BC='{bc_type}', method='{method}')"
    )
    colors = _color_gradient(len(t_snapshots))
    for i, (ti, Ti) in enumerate(zip(t_snapshots, T_snapshots)):
        ax.plot(x, Ti, color=colors[i], label=f"t={ti:.4f}", lw=1.5)
    ax.plot(x, T_ss, "k--", lw=1.5, label="Steady state")
    ax.set_xlabel("x")
    ax.set_ylabel("T(x, t)")
    ax.legend(fontsize=7, loc="best")
    plot_path = save_figure(fig, "heat_equation_snapshots.png", subdir="waves_pde")

    # --- Animation (40 frames, rebuild) ---
    n_anim = 40
    anim_indices = np.linspace(0, n_t, n_anim, dtype=int)
    anim_set = set(anim_indices.tolist())
    anim_frames: list[np.ndarray] = []
    T2 = T_init_arr.copy()
    T2 = _apply_bc_heat(T2)
    if 0 in anim_set:
        anim_frames.append(T2.copy())
        anim_set.discard(0)
    for step in range(1, n_t + 1):
        if method == "ftcs":
            T2_new = T2.copy()
            T2_new[1:-1] = T2[1:-1] + r_heat * (T2[2:] - 2 * T2[1:-1] + T2[:-2])
            T2_new = _apply_bc_heat(T2_new)
            T2 = T2_new
        # (skip CN re-run for animation: use FTCS approximation)
        if step in anim_set:
            anim_frames.append(T2.copy())
            anim_set.discard(step)
    while len(anim_frames) < n_anim:
        anim_frames.append(T2.copy())

    all_T = np.concatenate(anim_frames)
    pad = 0.1 * (all_T.max() - all_T.min()) + 1.0
    anim_path = _save_animation(
        anim_frames, x,
        filename="heat_equation.gif",
        subdir="waves_pde",
        y_label="T(x,t)",
        title="Heat Equation Evolution",
        y_lim=(all_T.min() - pad, all_T.max() + pad),
    )

    # --- CSV ---
    csv_data: dict[str, Any] = {"x": x.tolist(), "T_steady_state": T_ss.tolist()}
    for i, (ti, Ti) in enumerate(zip(t_snapshots, T_snapshots)):
        csv_data[f"T_t{ti:.5f}"] = Ti.tolist()
    csv_path = save_csv(csv_data, "heat_equation.csv", subdir="waves_pde")

    T_snapshots_flat = np.concatenate(T_snapshots).tolist()

    result = PhysicsResult(
        function_name="solve_heat_equation_fd",
        equation_latex=r"\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}",
        parameters={
            "length": length, "alpha": alpha, "t_max": t_max, "n_x": n_x,
            "T_left": T_left, "T_right": T_right, "bc_type": bc_type,
            "n_snapshots": n_snapshots, "method": method,
        },
        numerical_result={
            "heat_courant": float(r_heat),
            "stable": stable,
            "convergence_to_steady_state": convergence_to_steady,
        },
        arrays={
            "x": x.tolist(),
            "t_snapshots": [float(t) for t in t_snapshots],
            "T_snapshots": T_snapshots_flat,
            "T_steady_state": T_ss.tolist(),
        },
        scalars={
            "heat_courant": float(r_heat),
            "stable": float(stable),
            "convergence_to_steady_state": convergence_to_steady,
        },
        units={"x": "m", "t": "s", "T": "K", "alpha": "m^2/s"},
        assumptions=[
            "1D heat equation",
            "Homogeneous material (constant α)",
            "No heat sources/sinks",
        ],
        plot_path=plot_path,
        animation_path=anim_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# Register
register(
    name="solve_heat_equation_fd",
    description=(
        "Solve the 1-D heat equation ∂T/∂t = α∂²T/∂x² with FTCS or "
        "Crank-Nicolson finite differences. Supports Dirichlet, Neumann, "
        "and mixed boundary conditions."
    ),
    equation=r"\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}",
    category="simulations/pde",
    parameters={
        "length":      {"type": "float",  "default": 1.0,        "description": "Domain length"},
        "alpha":       {"type": "float",  "default": 1e-4,       "description": "Thermal diffusivity"},
        "t_max":       {"type": "float",  "default": 1.0,        "description": "Final time"},
        "n_x":         {"type": "int",    "default": 100,        "description": "Spatial grid points"},
        "T_left":      {"type": "float",  "default": 0.0,        "description": "Left boundary temperature"},
        "T_right":     {"type": "float",  "default": 100.0,      "description": "Right boundary temperature"},
        "T_initial":   {"type": "array",  "default": None,       "description": "Initial profile (optional)"},
        "bc_type":     {"type": "str",    "default": "dirichlet","description": "'dirichlet'|'neumann'|'mixed'"},
        "n_snapshots": {"type": "int",    "default": 5,          "description": "Number of snapshots"},
        "method":      {"type": "str",    "default": "ftcs",     "description": "'ftcs'|'cn'"},
    },
    returns=(
        "arrays: x, t_snapshots, T_snapshots (flattened), T_steady_state. "
        "scalars: heat_courant, stable, convergence_to_steady_state. "
        "plot, animation (GIF), CSV."
    ),
    fn=solve_heat_equation_fd,
)


# ===========================================================================
# 3. 1-D Poisson Equation  -d²u/dx² = f(x)
# ===========================================================================

def solve_poisson_1d(
    length: float = 1.0,
    source_function: str = "uniform",
    rhs_value: float = 1.0,
    T_left: float = 0.0,
    T_right: float = 0.0,
    n_x: int = 100,
) -> PhysicsResult:
    """Solve -d²u/dx² = f(x) on [0, L] with Dirichlet BCs via direct tridiagonal solve.

    Parameters
    ----------
    length          : domain length L
    source_function : 'uniform' | 'sine' | 'point'
    rhs_value       : magnitude of the source
    T_left          : left boundary value u(0)
    T_right         : right boundary value u(L)
    n_x             : number of grid points (including boundaries)
    """
    x = np.linspace(0.0, length, n_x)
    dx = length / (n_x - 1)
    L = length

    # --- Source term ---
    f = np.zeros(n_x)
    if source_function == "uniform":
        f[:] = rhs_value
    elif source_function == "sine":
        f = np.sin(np.pi * x / L)
    elif source_function == "point":
        mid = n_x // 2
        f[mid] = rhs_value / dx   # approximate delta function
    else:
        raise ValueError(f"Unknown source_function: {source_function!r}")

    # --- Build and solve tridiagonal system for interior points ---
    # -u_{i-1} + 2u_i - u_{i+1} = f_i * dx²
    n_int = n_x - 2  # number of interior points
    rhs = f[1:-1] * dx ** 2

    # Account for boundary conditions
    rhs[0] += T_left
    rhs[-1] += T_right

    # Tridiagonal matrix: (-1, 2, -1)
    A = (2.0 * np.eye(n_int)
         - np.eye(n_int, k=1)
         - np.eye(n_int, k=-1))

    u_int = np.linalg.solve(A, rhs)
    u = np.empty(n_x)
    u[0] = T_left
    u[-1] = T_right
    u[1:-1] = u_int

    # --- Analytical solutions ---
    u_analytical = None
    error_vs_analytical = None

    if source_function == "uniform" and T_left == 0.0 and T_right == 0.0:
        rho = rhs_value
        u_analytical = rho / 2.0 * x * (L - x)
        denom = np.max(np.abs(u_analytical))
        if denom > 0:
            error_vs_analytical = float(np.max(np.abs(u - u_analytical)) / denom)
        else:
            error_vs_analytical = float(np.max(np.abs(u - u_analytical)))

    elif source_function == "sine" and T_left == 0.0 and T_right == 0.0:
        u_analytical = (L / np.pi) ** 2 * np.sin(np.pi * x / L)
        denom = np.max(np.abs(u_analytical))
        if denom > 0:
            error_vs_analytical = float(np.max(np.abs(u - u_analytical)) / denom)
        else:
            error_vs_analytical = float(np.max(np.abs(u - u_analytical)))

    # --- Residual: max|A_matrix * u_int - rhs_int| ---
    # A_matrix * u_int should equal rhs
    residual_vec = A @ u_int - (f[1:-1] * dx ** 2 + np.array(
        [T_left] + [0.0] * (n_int - 2) + [T_right]
    ))
    max_residual = float(np.max(np.abs(residual_vec)))

    # --- Plot ---
    fig, ax = styled_figure(
        title=f"1-D Poisson Equation  (source='{source_function}', ρ={rhs_value})"
    )
    ax.plot(x, u, "b-", lw=2, label="Numerical")
    if u_analytical is not None:
        ax.plot(x, u_analytical, "r--", lw=1.5, label="Analytical")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.legend()
    plot_path = save_figure(fig, "poisson_1d.png", subdir="waves_pde")

    # --- CSV ---
    csv_data: dict[str, Any] = {"x": x.tolist(), "u": u.tolist()}
    if u_analytical is not None:
        csv_data["u_analytical"] = u_analytical.tolist()
    csv_path = save_csv(csv_data, "poisson_1d.csv", subdir="waves_pde")

    arrays: dict[str, Any] = {"x": x.tolist(), "u": u.tolist()}
    if u_analytical is not None:
        arrays["u_analytical"] = u_analytical.tolist()

    result = PhysicsResult(
        function_name="solve_poisson_1d",
        equation_latex=r"-\frac{d^2u}{dx^2} = f(x)",
        parameters={
            "length": length, "source_function": source_function,
            "rhs_value": rhs_value, "T_left": T_left, "T_right": T_right,
            "n_x": n_x,
        },
        numerical_result={"u_max": float(np.max(u)), "u_min": float(np.min(u))},
        arrays=arrays,
        scalars={"max_residual": max_residual},
        error_vs_analytical=error_vs_analytical,
        analytical_value=(u_analytical.tolist() if u_analytical is not None else None),
        assumptions=[
            "1D Poisson equation",
            "Dirichlet boundary conditions",
            "Direct tridiagonal solve (essentially exact)",
        ],
        plot_path=plot_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


# Register
register(
    name="solve_poisson_1d",
    description=(
        "Solve the 1-D Poisson equation -d²u/dx² = f(x) on [0, L] with "
        "Dirichlet BCs via direct tridiagonal matrix solve."
    ),
    equation=r"-\frac{d^2u}{dx^2} = f(x)",
    category="simulations/pde",
    parameters={
        "length":          {"type": "float", "default": 1.0,       "description": "Domain length L"},
        "source_function": {"type": "str",   "default": "uniform", "description": "'uniform'|'sine'|'point'"},
        "rhs_value":       {"type": "float", "default": 1.0,       "description": "Source magnitude"},
        "T_left":          {"type": "float", "default": 0.0,       "description": "Left BC value"},
        "T_right":         {"type": "float", "default": 0.0,       "description": "Right BC value"},
        "n_x":             {"type": "int",   "default": 100,       "description": "Grid points"},
    },
    returns=(
        "arrays: x, u, u_analytical (if available). "
        "scalars: max_residual. "
        "plot, CSV."
    ),
    fn=solve_poisson_1d,
)
