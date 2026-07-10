"""
2D Stable Fluids Simulation — physics_engine.advanced.fluids
=============================================================

Implements Jos Stam's stable fluids method for 2D incompressible Navier-Stokes.

Functions:
    simulate_fluid — stable fluids solver on an N×N grid
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, get_output_dir
from physics_engine._registry import register


# ---------------------------------------------------------------------------
# Core stable-fluids solver
# ---------------------------------------------------------------------------

def _idx(i: int, j: int, N: int) -> tuple[int, int]:
    """Clamp-boundary index helper."""
    return max(0, min(i, N - 1)), max(0, min(j, N - 1))


def _diffuse(
    field: np.ndarray,
    field_prev: np.ndarray,
    diff: float,
    dt: float,
    n_iter: int = 20,
) -> np.ndarray:
    """Diffuse field using implicit Gauss-Seidel iteration.

    Solves (I - diff * dt * Laplacian) * field = field_prev.
    """
    N = field.shape[0]
    a = dt * diff * N * N
    inv = 1.0 / (1.0 + 4.0 * a)
    out = field.copy()
    for _ in range(n_iter):
        out[1:-1, 1:-1] = (
            field_prev[1:-1, 1:-1]
            + a * (out[2:, 1:-1] + out[:-2, 1:-1] + out[1:-1, 2:] + out[1:-1, :-2])
        ) * inv
        # Boundary: zero-flux (Neumann) — copy edge
        out[0, :]  = out[1, :]
        out[-1, :] = out[-2, :]
        out[:, 0]  = out[:, 1]
        out[:, -1] = out[:, -2]
    return out


def _advect(
    field: np.ndarray,
    field_prev: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Semi-Lagrangian advection (backtrace + bilinear interpolation)."""
    N = field.shape[0]
    out = np.zeros_like(field)
    dt0 = dt * N

    i_arr = np.arange(N)
    j_arr = np.arange(N)
    ii, jj = np.meshgrid(i_arr, j_arr, indexing="ij")

    # Backtrace positions
    x = ii - dt0 * u
    y = jj - dt0 * v

    # Clamp
    x = np.clip(x, 0.5, N - 1.5)
    y = np.clip(y, 0.5, N - 1.5)

    i0 = np.floor(x).astype(int)
    j0 = np.floor(y).astype(int)
    i1 = i0 + 1
    j1 = j0 + 1

    # Clamp indices
    i0 = np.clip(i0, 0, N - 1)
    i1 = np.clip(i1, 0, N - 1)
    j0 = np.clip(j0, 0, N - 1)
    j1 = np.clip(j1, 0, N - 1)

    s1 = x - i0
    s0 = 1.0 - s1
    t1 = y - j0
    t0 = 1.0 - t1

    out = (
        s0 * (t0 * field_prev[i0, j0] + t1 * field_prev[i0, j1]) +
        s1 * (t0 * field_prev[i1, j0] + t1 * field_prev[i1, j1])
    )

    # Boundary
    out[0, :]  = out[1, :]
    out[-1, :] = out[-2, :]
    out[:, 0]  = out[:, 1]
    out[:, -1] = out[:, -2]

    return out


def _project(
    u: np.ndarray,
    v: np.ndarray,
    n_iter: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce incompressibility via Gauss-Seidel Poisson solve.

    Computes pressure correction to make velocity divergence-free.
    """
    N = u.shape[0]
    h = 1.0 / N

    # Divergence
    div = np.zeros((N, N))
    div[1:-1, 1:-1] = -0.5 * h * (
        u[2:, 1:-1] - u[:-2, 1:-1] + v[1:-1, 2:] - v[1:-1, :-2]
    )

    p = np.zeros((N, N))
    for _ in range(n_iter):
        p[1:-1, 1:-1] = (
            div[1:-1, 1:-1]
            + p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2]
        ) / 4.0
        # Boundary
        p[0, :]  = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, 0]  = p[:, 1]
        p[:, -1] = p[:, -2]

    # Subtract pressure gradient
    u[1:-1, 1:-1] -= 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1]) / h
    v[1:-1, 1:-1] -= 0.5 * (p[1:-1, 2:] - p[1:-1, :-2]) / h

    # Boundary
    u[0, :] = u[-1, :] = 0.0
    v[:, 0] = v[:, -1] = 0.0

    return u, v


def _add_source(
    u: np.ndarray,
    v: np.ndarray,
    density: np.ndarray,
    force_type: str,
    step: int,
    N: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add velocity and density sources for the chosen force_type."""
    cx = N // 2
    cy = N // 2
    r  = max(1, N // 16)

    if force_type == "smoke":
        # Inject density at bottom centre
        j_bot = N // 4
        density[cx - r:cx + r, j_bot - r:j_bot + r] += 1.0 * dt * N
        # Upward velocity
        v[cx - r:cx + r, j_bot - r:j_bot + r] += 2.0 * dt * N

    elif force_type == "vortex":
        # Circular velocity field at centre
        ii = np.arange(N)
        jj = np.arange(N)
        xi, yj = np.meshgrid(ii, jj, indexing="ij")
        dx = xi - cx
        dy = yj - cy
        dist2 = dx ** 2 + dy ** 2 + 1.0
        strength = 5.0 * dt * N
        u += -strength * dy / dist2
        v +=  strength * dx / dist2

    elif force_type == "buoyancy":
        # Inject density at bottom centre
        j_bot = N // 4
        density[cx - r:cx + r, j_bot - r:j_bot + r] += 0.5 * dt * N
        # Buoyancy: upward force proportional to density
        v += 2.0 * dt * density

    return u, v, density


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_fluid(
    grid_size: int = 64,
    n_steps: int = 100,
    dt: float = 0.1,
    viscosity: float = 0.0001,
    diffusion: float = 0.0001,
    force_type: str = "smoke",
    save_frames: int = 20,
) -> PhysicsResult:
    r"""Simulate 2D incompressible fluid using the stable fluids method (Stam 1999).

    Parameters
    ----------
    grid_size : int
        Grid resolution N (N×N cells).
    n_steps : int
        Number of timesteps.
    dt : float
        Timestep size.
    viscosity : float
        Kinematic viscosity coefficient.
    diffusion : float
        Density diffusion coefficient.
    force_type : str
        Source type: ``'smoke'``, ``'vortex'``, or ``'buoyancy'``.
    save_frames : int
        Number of density snapshots to save (evenly spaced).

    Returns
    -------
    PhysicsResult
        arrays: density_final (N²), vx_final, vy_final, density_history (stacked).
        scalars: grid_size, n_steps, max_velocity.
        plot_path: final density heatmap + velocity streamlines.
        animation_path: GIF of density evolution.
    """
    N = grid_size

    # State arrays
    u       = np.zeros((N, N))  # x-velocity
    v       = np.zeros((N, N))  # y-velocity
    density = np.zeros((N, N))

    # Frame-save schedule
    frame_interval = max(1, n_steps // save_frames)
    frame_indices  = set(
        range(frame_interval - 1, n_steps, frame_interval)
    )
    frame_indices.add(n_steps - 1)

    density_history: list[np.ndarray] = []
    saved_steps: list[int] = []

    # Main loop
    for step in range(n_steps):
        # 1. Add sources to velocity and density (modifies u, v, density in-place)
        u_prev = u.copy()
        v_prev = v.copy()
        u, v, density = _add_source(u, v, density, force_type, step, N, dt)

        # 2. Velocity step: diffuse → project → advect → project
        u_src = u.copy()   # post-source velocity (used as "prev" for diffuse)
        v_src = v.copy()
        u = _diffuse(u, u_src, viscosity, dt)
        v = _diffuse(v, v_src, viscosity, dt)
        u, v = _project(u, v)

        u_diff = u.copy()  # post-diffuse velocity for advect backtrace
        v_diff = v.copy()
        u = _advect(u, u_src, u_diff, v_diff, dt)
        v = _advect(v, v_src, u_diff, v_diff, dt)
        u, v = _project(u, v)

        # 3. Density step: diffuse → advect (using the source-augmented density)
        d_src = density.copy()   # density after source injection
        density = _diffuse(density, d_src, diffusion, dt)
        d_diff = density.copy()
        density = _advect(density, d_src, u, v, dt)

        # Clamp negative density (numerical diffusion artefact)
        density = np.maximum(density, 0.0)

        if step in frame_indices and len(density_history) < save_frames:
            density_history.append(density.copy())
            saved_steps.append(step)

    # Ensure at least one frame
    if not density_history:
        density_history.append(density.copy())

    max_velocity = float(np.sqrt(u ** 2 + v ** 2).max())

    # Stack density history
    density_history_arr = np.array(density_history)  # shape (n_frames, N, N)

    arrays: dict[str, Any] = {
        "density_final":   density.ravel().tolist(),
        "vx_final":        u.ravel().tolist(),
        "vy_final":        v.ravel().tolist(),
        "density_history": density_history_arr.reshape(-1, N * N).tolist(),
    }

    scalars: dict[str, float] = {
        "grid_size":    float(N),
        "n_steps":      float(n_steps),
        "max_velocity": float(max_velocity),
    }

    # --- Plot: final density + streamlines ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Stable Fluids ({force_type}) — N={N}, steps={n_steps}", fontsize=12
    )

    ax_d = axes[0]
    im = ax_d.imshow(
        density.T, origin="lower", cmap="inferno",
        aspect="equal", interpolation="bilinear",
    )
    plt.colorbar(im, ax=ax_d, label="Density")
    ax_d.set_title("Final density field")
    ax_d.set_xlabel("i")
    ax_d.set_ylabel("j")

    ax_s = axes[1]
    # Downsample for streamplot
    ds = max(1, N // 32)
    xs = np.arange(0, N, ds)
    ys = np.arange(0, N, ds)
    U_down = u[::ds, ::ds]
    V_down = v[::ds, ::ds]
    speed   = np.sqrt(U_down ** 2 + V_down ** 2) + 1e-30
    ax_s.imshow(
        density.T, origin="lower", cmap="inferno",
        aspect="equal", alpha=0.5, interpolation="bilinear",
        extent=[0, N, 0, N],
    )
    try:
        ax_s.streamplot(
            xs.astype(float), ys.astype(float),
            U_down.T, V_down.T,
            color=speed.T, cmap="cool", linewidth=0.8, density=1.0,
        )
    except Exception:
        # streamplot can fail if velocity is zero everywhere
        pass
    ax_s.set_title("Velocity streamlines")
    ax_s.set_xlabel("i")
    ax_s.set_ylabel("j")

    fig.tight_layout()
    plot_path = save_figure(
        fig, f"fluid_{force_type}_final.png", subdir="advanced/fluids"
    )

    # --- Animation ---
    animation_path = _make_fluid_gif(density_history, force_type, saved_steps, dt, N)

    result = PhysicsResult(
        function_name="simulate_fluid",
        equation_latex=(
            r"\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u}"
            r" = -\nabla p + \nu\nabla^2\mathbf{u}"
        ),
        parameters={
            "grid_size":  grid_size,
            "n_steps":    n_steps,
            "dt":         dt,
            "viscosity":  viscosity,
            "diffusion":  diffusion,
            "force_type": force_type,
            "save_frames": save_frames,
        },
        numerical_result={
            "max_velocity": float(max_velocity),
            "n_frames_saved": len(density_history),
        },
        arrays=arrays,
        scalars=scalars,
        units={
            "density_final": "a.u.",
            "vx_final":      "grid units / timestep",
            "vy_final":      "grid units / timestep",
        },
        assumptions=[
            "Stable fluids method (Stam 1999)",
            "Incompressible Navier-Stokes",
            "2D on periodic grid",
            "Gauss-Seidel solver (20 iterations per step)",
        ],
        plot_path=plot_path,
        animation_path=animation_path,
        metadata={
            "force_type": force_type,
            "category":   "advanced/fluids",
        },
    )
    result.build_accuracy_statement()
    return result


def _make_fluid_gif(
    density_frames: list[np.ndarray],
    force_type: str,
    saved_steps: list[int],
    dt: float,
    N: int,
    fps: int = 5,
) -> str:
    """Create animated GIF of density field evolution."""
    n_frames = len(density_frames)
    d_max    = max(float(d.max()) for d in density_frames) + 1e-30

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title(f"Fluid ({force_type})")
    ax.set_xlabel("i")
    ax.set_ylabel("j")

    im = ax.imshow(
        density_frames[0].T, origin="lower", cmap="inferno",
        vmin=0.0, vmax=d_max, aspect="equal", interpolation="bilinear",
    )
    plt.colorbar(im, ax=ax, label="Density")
    time_text = ax.text(
        0.02, 0.96, f"step 0", transform=ax.transAxes,
        color="white", fontsize=9,
    )

    def init():
        im.set_data(density_frames[0].T)
        time_text.set_text("step 0")
        return im, time_text

    def animate(frame_idx: int):
        im.set_data(density_frames[frame_idx].T)
        s = saved_steps[frame_idx] if frame_idx < len(saved_steps) else frame_idx
        time_text.set_text(f"step {s}  t={s * dt:.2f}")
        return im, time_text

    anim = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=n_frames, interval=int(1000 / fps), blit=False,
    )

    out_dir  = get_output_dir("advanced/fluids")
    gif_path = str(out_dir / f"fluid_{force_type}.gif")
    writer   = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# TOOL_REGISTRY
# ---------------------------------------------------------------------------

register(
    name="simulate_fluid",
    description=(
        "2D incompressible fluid simulation using the stable fluids method (Stam 1999). "
        "Operator-split Navier-Stokes: add sources → diffuse → advect → project. "
        "Produces density heatmap, velocity streamlines, and animated GIF."
    ),
    equation=(
        r"\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u}"
        r" = -\nabla p + \nu\nabla^2\mathbf{u}"
    ),
    category="advanced/fluids",
    parameters={
        "grid_size": {
            "type": "int", "description": "N×N grid resolution",
            "default": 64, "min": 16,
        },
        "n_steps": {
            "type": "int", "description": "Number of timesteps",
            "default": 100, "min": 10,
        },
        "dt": {
            "type": "float", "description": "Timestep size",
            "default": 0.1, "min": 0.001,
        },
        "viscosity": {
            "type": "float", "description": "Kinematic viscosity coefficient",
            "default": 0.0001, "min": 0.0,
        },
        "diffusion": {
            "type": "float", "description": "Density diffusion coefficient",
            "default": 0.0001, "min": 0.0,
        },
        "force_type": {
            "type": "str",
            "description": "Source type: smoke|vortex|buoyancy",
            "default": "smoke",
        },
        "save_frames": {
            "type": "int", "description": "Number of density frames to save",
            "default": 20, "min": 1,
        },
    },
    returns=(
        "arrays[density_final (N²), vx_final, vy_final, density_history]; "
        "scalars[grid_size, n_steps, max_velocity]; "
        "metadata[force_type]; plot_path; animation_path"
    ),
    fn=simulate_fluid,
)
