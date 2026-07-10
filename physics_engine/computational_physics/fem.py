"""
Computational Physics — 1D Finite Element Method
=================================================

Minimal 1D FEM for the Poisson equation  -u'' = f(x), u(0)=u_L, u(L)=u_R,
using linear (hat) basis functions and Gauss quadrature for load assembly.

Public API
----------
    solve_fem_1d   — assemble and solve the FEM system, compare to analytical
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Source function helpers
# ---------------------------------------------------------------------------

def _source_fn(source_type: str, f_value: float, L: float):
    """Return a callable f(x) for the chosen source type."""
    if source_type == 'uniform':
        return lambda x: np.full_like(np.asarray(x, dtype=float), f_value)
    elif source_type == 'sine':
        return lambda x: np.sin(np.pi * np.asarray(x, dtype=float) / L)
    elif source_type == 'quadratic':
        return lambda x: np.asarray(x, dtype=float) ** 2
    else:
        raise ValueError(f"Unknown source_type '{source_type}'.")


def _analytical_solution(source_type: str, f_value: float, L: float,
                         u_left: float, u_right: float, x: np.ndarray) -> np.ndarray | None:
    """Return the exact solution when available."""
    linear_part = u_left + (u_right - u_left) * x / L
    if source_type == 'uniform':
        # -u'' = c  =>  u = c/2 * x*(L-x) + linear
        return linear_part + f_value / 2.0 * x * (L - x)
    elif source_type == 'sine' and u_left == 0.0 and u_right == 0.0:
        # -u'' = sin(πx/L)  =>  u = (L/π)² sin(πx/L)
        return (L / np.pi) ** 2 * np.sin(np.pi * x / L)
    else:
        return None


# ---------------------------------------------------------------------------
# FEM assembly
# ---------------------------------------------------------------------------

def _assemble_fem(n_elements: int, L: float, f_fn) -> tuple[np.ndarray, np.ndarray]:
    """
    Build global stiffness matrix K and load vector f for 1D linear FEM.

    Linear elements: k_local = 1/h * [[1, -1], [-1, 1]]
    Load assembled with 2-point Gauss quadrature on each element.

    Returns K (n_dof x n_dof) and F (n_dof,) for interior+boundary nodes.
    """
    n_nodes = n_elements + 1
    h = L / n_elements

    K = np.zeros((n_nodes, n_nodes))
    F = np.zeros(n_nodes)

    # Gauss quadrature points and weights on reference element [-1, 1]
    gauss_pts = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    gauss_wts = np.array([1.0, 1.0])

    k_local = np.array([[1.0 / h, -1.0 / h],
                        [-1.0 / h, 1.0 / h]])

    for e in range(n_elements):
        x_left = e * h
        x_right = (e + 1) * h
        global_nodes = [e, e + 1]

        # Assemble stiffness
        for i_loc in range(2):
            for j_loc in range(2):
                K[global_nodes[i_loc], global_nodes[j_loc]] += k_local[i_loc, j_loc]

        # Assemble load using Gauss quadrature
        # Map reference coord ξ in [-1,1] to physical x in [x_left, x_right]:
        # x = x_left + (ξ+1)/2 * h,  dx = h/2 * dξ
        for gp, gw in zip(gauss_pts, gauss_wts):
            xi = gp
            x_phys = x_left + (xi + 1.0) / 2.0 * h
            # Shape functions: N1=(1-xi)/2, N2=(1+xi)/2
            N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])
            f_val = float(f_fn(x_phys))
            jac = h / 2.0
            for i_loc in range(2):
                F[global_nodes[i_loc]] += gw * N[i_loc] * f_val * jac

    return K, F


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def solve_fem_1d(
    source_type: str = 'uniform',
    f_value: float = 1.0,
    L: float = 1.0,
    n_elements: int = 20,
    u_left: float = 0.0,
    u_right: float = 0.0,
) -> PhysicsResult:
    """
    Solve the 1D Poisson equation  -u'' = f(x)  using linear FEM.

    Parameters
    ----------
    source_type : 'uniform' | 'sine' | 'quadratic'
    f_value     : constant source value (used by 'uniform')
    L           : domain length
    n_elements  : number of linear elements
    u_left      : Dirichlet BC at x=0
    u_right     : Dirichlet BC at x=L
    """
    h = L / n_elements
    x = np.linspace(0.0, L, n_elements + 1)

    f_fn = _source_fn(source_type, f_value, L)
    K, F = _assemble_fem(n_elements, L, f_fn)

    n_nodes = n_elements + 1

    # Apply Dirichlet BCs by striking first/last rows and columns
    # Adjust RHS for known BCs
    F -= K[:, 0] * u_left
    F -= K[:, -1] * u_right

    # Extract interior system
    K_int = K[1:-1, 1:-1]
    F_int = F[1:-1]

    u_int = np.linalg.solve(K_int, F_int)
    u_fem = np.concatenate([[u_left], u_int, [u_right]])

    # Analytical comparison
    u_exact = _analytical_solution(source_type, f_value, L, u_left, u_right, x)
    error_vs_analytical = None
    max_error = None

    if u_exact is not None:
        diff = np.abs(u_fem - u_exact)
        max_diff = float(np.max(diff))
        denom = float(np.max(np.abs(u_exact))) if np.max(np.abs(u_exact)) > 0 else 1.0
        max_error = max_diff / denom
        error_vs_analytical = max_error

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, u_fem, 'b-o', markersize=3, label="FEM solution")
    if u_exact is not None:
        ax.plot(x, u_exact, 'r--', label="Analytical")
    ax.set_title(f"1D FEM — Poisson eq, source={source_type}, n_elements={n_elements}")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.legend()
    ax.grid(True, alpha=0.35)
    plot_path = save_figure(fig, f"fem_{source_type}_n{n_elements}.png",
                            subdir="computational_physics/fem")

    scalars: dict[str, float] = {
        "n_elements": float(n_elements),
        "h": float(h),
    }
    if max_error is not None:
        scalars["max_error"] = max_error

    result = PhysicsResult(
        function_name="solve_fem_1d",
        equation_latex=r"-\frac{d^2u}{dx^2} = f(x)",
        parameters=dict(
            source_type=source_type, f_value=f_value, L=L,
            n_elements=n_elements, u_left=u_left, u_right=u_right,
        ),
        numerical_result=u_fem.tolist(),
        arrays={
            "x": x.tolist(),
            "u_fem": u_fem.tolist(),
            "u_analytical": u_exact.tolist() if u_exact is not None else None,
        },
        scalars=scalars,
        error_vs_analytical=error_vs_analytical,
        plot_path=plot_path,
        assumptions=[
            "Linear (hat) basis functions — O(h²) accuracy",
            "1D only — no 2D/3D mesh generation",
            "Poisson equation only — no time-dependent or nonlinear problems",
            "Direct solver (numpy.linalg.solve) — not scalable beyond ~10000 DOF",
        ],
        metadata={"source_type": source_type, "n_elements": n_elements},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

register(
    name="solve_fem_1d",
    description="1D Finite Element Method for Poisson equation using linear hat functions.",
    equation=r"-\frac{d^2u}{dx^2} = f(x)",
    category="computational_physics/fem",
    parameters={
        "source_type": {"type": "str", "description": "uniform | sine | quadratic", "default": "uniform"},
        "f_value": {"type": "float", "description": "Source value (uniform)", "default": 1.0},
        "L": {"type": "float", "description": "Domain length", "default": 1.0, "min": 0.01},
        "n_elements": {"type": "int", "description": "Number of linear elements", "default": 20, "min": 2},
        "u_left": {"type": "float", "description": "Left BC value", "default": 0.0},
        "u_right": {"type": "float", "description": "Right BC value", "default": 0.0},
    },
    returns="PhysicsResult with x, u_fem, u_analytical arrays; max_error, h, n_elements scalars",
    fn=solve_fem_1d,
)
