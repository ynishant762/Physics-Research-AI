"""
Computational Physics — PDE Solvers
=====================================

General finite-difference PDE solver supporting heat, wave, and Poisson
equations from a single configurable interface.

Public API
----------
    solve_pde   — dispatch to heat / wave / poisson sub-solvers
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.linalg

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, get_output_dir
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_initial_condition(x: np.ndarray, ic_type: str, bc_left: float,
                            bc_right: float) -> np.ndarray:
    """Generate initial condition array (includes BC endpoints)."""
    u = np.zeros_like(x)
    L = x[-1] - x[0]
    mid = x[0] + 0.5 * L
    if ic_type == 'gaussian':
        sigma = L / 8.0
        u = np.exp(-0.5 * ((x - mid) / sigma) ** 2)
    elif ic_type == 'sine':
        u = np.sin(np.pi * (x - x[0]) / L)
    elif ic_type == 'step':
        u = np.where(x < mid, 1.0, 0.0).astype(float)
    else:
        u = np.sin(np.pi * (x - x[0]) / L)
    # Enforce BCs
    u[0] = bc_left
    u[-1] = bc_right
    return u


def _source_array(x: np.ndarray, source_function: str) -> np.ndarray:
    """Return RHS source array for Poisson equation."""
    L = x[-1] - x[0]
    if source_function == 'sine':
        return np.sin(np.pi * (x - x[0]) / L)
    elif source_function == 'uniform':
        return np.ones_like(x)
    else:  # 'zero'
        return np.zeros_like(x)


# ---------------------------------------------------------------------------
# Sub-solver: Heat equation  ∂T/∂t = α ∂²T/∂x²
# ---------------------------------------------------------------------------

def _solve_heat(length, alpha, t_max, n_x, bc_left, bc_right, ic_type,
                n_snapshots, method):
    x = np.linspace(0.0, length, n_x)
    h = x[1] - x[0]
    u = _make_initial_condition(x, ic_type, bc_left, bc_right)

    # Choose stable dt for FTCS (r = alpha*dt/h² <= 0.5)
    r_target = 0.45
    dt_stable = r_target * h ** 2 / alpha
    dt = dt_stable
    n_t = max(1, int(t_max / dt))
    dt = t_max / n_t
    r = alpha * dt / h ** 2  # Courant-like number for heat

    snapshot_indices = set(
        int(i * n_t / (n_snapshots - 1)) for i in range(n_snapshots - 1)
    )
    snapshot_indices.add(n_t)
    snapshot_indices = sorted(snapshot_indices)

    t_snapshots = []
    u_snapshots = []

    if method == 'crank_nicolson':
        # Build tridiagonal matrices for CN scheme
        N = n_x - 2  # interior points
        r2 = r / 2.0
        diag_A = np.full(N, 1.0 + 2.0 * r2)
        off_A = np.full(N - 1, -r2)
        diag_B = np.full(N, 1.0 - 2.0 * r2)
        off_B = np.full(N - 1, r2)
        A = np.diag(diag_A) + np.diag(off_A, 1) + np.diag(off_A, -1)
        B = np.diag(diag_B) + np.diag(off_B, 1) + np.diag(off_B, -1)
        u_int = u[1:-1].copy()
        snap_set = set(snapshot_indices)
        for step in range(1, n_t + 1):
            rhs = B @ u_int
            # BC contributions (they remain 0 for zero BCs)
            rhs[0] += r2 * (bc_left + bc_left)
            rhs[-1] += r2 * (bc_right + bc_right)
            u_int = np.linalg.solve(A, rhs)
            if step in snap_set:
                u_full = np.concatenate([[bc_left], u_int, [bc_right]])
                t_snapshots.append(step * dt)
                u_snapshots.append(u_full.copy())
    else:  # FTCS
        snap_set = set(snapshot_indices)
        for step in range(1, n_t + 1):
            u_new = u.copy()
            u_new[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
            u_new[0] = bc_left
            u_new[-1] = bc_right
            u = u_new
            if step in snap_set:
                t_snapshots.append(step * dt)
                u_snapshots.append(u.copy())

    stable = 1 if r <= 0.5 else 0
    return x, np.array(t_snapshots), np.array(u_snapshots), r, stable


# ---------------------------------------------------------------------------
# Sub-solver: Wave equation  ∂²u/∂t² = c² ∂²u/∂x²
# ---------------------------------------------------------------------------

def _solve_wave(length, c, t_max, n_x, bc_left, bc_right, ic_type,
                n_snapshots, method):
    x = np.linspace(0.0, length, n_x)
    h = x[1] - x[0]
    u = _make_initial_condition(x, ic_type, bc_left, bc_right)

    # Choose stable dt: Courant number C = c*dt/h <= 1
    C_target = 0.9
    dt = C_target * h / c
    n_t = max(1, int(t_max / dt))
    dt = t_max / n_t
    C = c * dt / h  # wave Courant number

    # Initialise with zero velocity
    u_prev = u.copy()
    # First step using u_tt = 0 => u_1 = u_0
    u_curr = u.copy()

    snapshot_indices = sorted(set(
        int(i * n_t / max(n_snapshots - 1, 1)) for i in range(n_snapshots)
    ) | {n_t})

    t_snapshots = []
    u_snapshots = []
    snap_set = set(snapshot_indices)

    # First step (half-step approximation)
    u_next = np.zeros_like(u)
    u_next[1:-1] = (u_curr[1:-1]
                    + 0.5 * C ** 2 * (u_curr[2:] - 2 * u_curr[1:-1] + u_curr[:-2]))
    u_next[0] = bc_left
    u_next[-1] = bc_right
    u_prev = u_curr.copy()
    u_curr = u_next.copy()

    if 0 in snap_set:
        t_snapshots.append(0.0)
        u_snapshots.append(u_prev.copy())

    for step in range(1, n_t + 1):
        u_next = np.zeros_like(u)
        u_next[1:-1] = (2 * u_curr[1:-1] - u_prev[1:-1]
                        + C ** 2 * (u_curr[2:] - 2 * u_curr[1:-1] + u_curr[:-2]))
        u_next[0] = bc_left
        u_next[-1] = bc_right
        u_prev = u_curr
        u_curr = u_next
        if step in snap_set:
            t_snapshots.append(step * dt)
            u_snapshots.append(u_curr.copy())

    stable = 1 if C <= 1.0 else 0
    return x, np.array(t_snapshots), np.array(u_snapshots), C, stable


# ---------------------------------------------------------------------------
# Sub-solver: Poisson equation  -∂²u/∂x² = f(x)
# ---------------------------------------------------------------------------

def _solve_poisson(length, n_x, bc_left, bc_right, source_function):
    x = np.linspace(0.0, length, n_x)
    h = x[1] - x[0]
    f = _source_array(x, source_function)

    N = n_x - 2  # interior points
    # Build tridiagonal matrix  (-1/h²)(u_{i-1} - 2u_i + u_{i+1}) = f_i
    diag = np.full(N, 2.0 / h ** 2)
    off = np.full(N - 1, -1.0 / h ** 2)
    A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)

    rhs = f[1:-1].copy()
    # BC contributions
    rhs[0] += bc_left / h ** 2
    rhs[-1] += bc_right / h ** 2

    u_int = np.linalg.solve(A, rhs)
    u = np.concatenate([[bc_left], u_int, [bc_right]])

    # Analytical solution for uniform source (f=1, zero BCs)
    error_vs_analytical = None
    if source_function == 'uniform' and bc_left == 0.0 and bc_right == 0.0:
        f_val = 1.0
        u_exact = f_val / 2.0 * x * (length - x)
        err = np.max(np.abs(u - u_exact))
        denom = np.max(np.abs(u_exact)) if np.max(np.abs(u_exact)) > 0 else 1.0
        error_vs_analytical = float(err / denom)

    return x, u, error_vs_analytical


# ---------------------------------------------------------------------------
# Public function: solve_pde
# ---------------------------------------------------------------------------

def solve_pde(
    equation_type: str = 'heat',
    length: float = 1.0,
    alpha_or_c: float = 1.0,
    t_max: float = 1.0,
    n_x: int = 100,
    bc_left: float = 0.0,
    bc_right: float = 0.0,
    ic_type: str = 'gaussian',
    source_function: str = 'zero',
    n_snapshots: int = 5,
    method: str = 'ftcs',
) -> PhysicsResult:
    """
    General finite-difference PDE solver.

    Parameters
    ----------
    equation_type : 'heat' | 'wave' | 'poisson'
    length        : domain length [0, length]
    alpha_or_c    : thermal diffusivity (heat) or wave speed (wave)
    t_max         : end time (ignored for Poisson)
    n_x           : number of spatial grid points
    bc_left/right : Dirichlet boundary values
    ic_type       : 'gaussian' | 'sine' | 'step'
    source_function: 'zero' | 'uniform' | 'sine'  (Poisson only)
    n_snapshots   : number of time snapshots to store
    method        : 'ftcs' | 'crank_nicolson' (heat/wave) | 'direct' (poisson)
    """
    eq_type = equation_type.lower()

    latex_map = {
        'heat': r"\partial_t T = \alpha \partial_{xx} T",
        'wave': r"\partial_{tt} u = c^2 \partial_{xx} u",
        'poisson': r"-\partial_{xx} u = f(x)",
    }
    latex = latex_map.get(eq_type, "")

    params = dict(
        equation_type=equation_type,
        length=length,
        alpha_or_c=alpha_or_c,
        t_max=t_max,
        n_x=n_x,
        bc_left=bc_left,
        bc_right=bc_right,
        ic_type=ic_type,
        source_function=source_function,
        n_snapshots=n_snapshots,
        method=method,
    )

    error_vs_analytical = None
    subdir = "computational_physics/pde"

    if eq_type == 'heat':
        x, t_snaps, u_snaps, courant, stable = _solve_heat(
            length, alpha_or_c, t_max, n_x, bc_left, bc_right,
            ic_type, n_snapshots, method
        )

        # Plot
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_title(f"Heat Equation ({method.upper()}): snapshots")
        for i, (t_val, u_val) in enumerate(zip(t_snaps, u_snaps)):
            ax.plot(x, u_val, label=f"t={t_val:.3f}")
        ax.set_xlabel("x")
        ax.set_ylabel("T(x,t)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)
        plot_path = save_figure(fig, "heat.png", subdir=subdir)

        result = PhysicsResult(
            function_name="solve_pde",
            equation_latex=latex,
            parameters=params,
            numerical_result=float(u_snaps[-1].max()),
            arrays={
                "x": x.tolist(),
                "t_snapshots": t_snaps.tolist(),
                "u_snapshots": u_snaps.tolist(),
            },
            scalars={"stable": float(stable), "courant_number": float(courant)},
            metadata={"equation_type": equation_type, "method": method},
            plot_path=plot_path,
            assumptions=[
                "Uniform grid spacing",
                "Dirichlet boundary conditions",
                f"Stability criterion r = α·dt/h² ≤ 0.5 {'satisfied' if stable else 'VIOLATED'}",
            ],
        )

    elif eq_type == 'wave':
        x, t_snaps, u_snaps, courant, stable = _solve_wave(
            length, alpha_or_c, t_max, n_x, bc_left, bc_right,
            ic_type, n_snapshots, method
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_title(f"Wave Equation (FTCS): snapshots")
        for i, (t_val, u_val) in enumerate(zip(t_snaps, u_snaps)):
            ax.plot(x, u_val, label=f"t={t_val:.3f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x,t)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)
        plot_path = save_figure(fig, "wave.png", subdir=subdir)

        result = PhysicsResult(
            function_name="solve_pde",
            equation_latex=latex,
            parameters=params,
            numerical_result=float(u_snaps[-1].max()),
            arrays={
                "x": x.tolist(),
                "t_snapshots": t_snaps.tolist(),
                "u_snapshots": u_snaps.tolist(),
            },
            scalars={"stable": float(stable), "courant_number": float(courant)},
            metadata={"equation_type": equation_type, "method": method},
            plot_path=plot_path,
            assumptions=[
                "Uniform grid spacing",
                "Dirichlet boundary conditions",
                f"CFL condition C = c·dt/h ≤ 1 {'satisfied' if stable else 'VIOLATED'}",
            ],
        )

    elif eq_type == 'poisson':
        x, u, error_vs_analytical = _solve_poisson(
            length, n_x, bc_left, bc_right, source_function
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_title(f"Poisson Equation (source={source_function})")
        ax.plot(x, u, 'b-', label="FD solution")
        if error_vs_analytical is not None:
            from physics_engine.computational_physics.pde import _source_array
            u_exact = 0.5 * x * (length - x)
            ax.plot(x, u_exact, 'r--', label="Analytical")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x)")
        ax.legend()
        ax.grid(True, alpha=0.35)
        plot_path = save_figure(fig, "poisson.png", subdir=subdir)

        scalars: dict = {"stable": 1.0, "courant_number": 0.0}
        result = PhysicsResult(
            function_name="solve_pde",
            equation_latex=latex,
            parameters=params,
            numerical_result=float(u.max()),
            arrays={
                "x": x.tolist(),
                "t_snapshots": None,
                "u": u.tolist(),
            },
            scalars=scalars,
            error_vs_analytical=error_vs_analytical,
            metadata={"equation_type": equation_type, "method": "direct"},
            plot_path=plot_path,
            assumptions=[
                "Uniform grid spacing",
                "Dirichlet boundary conditions",
                "Second-order finite differences",
            ],
        )
    else:
        raise ValueError(f"Unknown equation_type '{equation_type}'. Use 'heat', 'wave', or 'poisson'.")

    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

register(
    name="solve_pde",
    description="General finite-difference PDE solver for heat, wave, and Poisson equations.",
    equation=r"\partial_t T = \alpha \partial_{xx} T \;|\; \partial_{tt} u = c^2 \partial_{xx} u \;|\; -\partial_{xx} u = f(x)",
    category="computational_physics/pde",
    parameters={
        "equation_type": {"type": "str", "description": "heat | wave | poisson", "default": "heat"},
        "length": {"type": "float", "description": "Domain length", "default": 1.0, "min": 0.01},
        "alpha_or_c": {"type": "float", "description": "Thermal diffusivity or wave speed", "default": 1.0, "min": 1e-6},
        "t_max": {"type": "float", "description": "End time (ignored for Poisson)", "default": 1.0, "min": 1e-6},
        "n_x": {"type": "int", "description": "Number of spatial grid points", "default": 100, "min": 10},
        "bc_left": {"type": "float", "description": "Left boundary value", "default": 0.0},
        "bc_right": {"type": "float", "description": "Right boundary value", "default": 0.0},
        "ic_type": {"type": "str", "description": "Initial condition type", "default": "gaussian"},
        "source_function": {"type": "str", "description": "Source term for Poisson: zero | uniform | sine", "default": "zero"},
        "n_snapshots": {"type": "int", "description": "Number of time snapshots", "default": 5, "min": 2},
        "method": {"type": "str", "description": "ftcs | crank_nicolson | direct", "default": "ftcs"},
    },
    returns="PhysicsResult with x, t_snapshots, u_snapshots arrays; courant_number and stable scalars",
    fn=solve_pde,
)
