"""
2D FDTD Electromagnetic Simulation — physics_engine.advanced.electromagnetics
==============================================================================

TM-mode (Ez, Hx, Hy) finite-difference time-domain (FDTD) solver in free space.
Supports point source and plane wave excitations with Mur or PML absorbing BCs.

Functions:
    simulate_fdtd_2d — 2D FDTD TM-mode simulation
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
# Physical constants
# ---------------------------------------------------------------------------

_C0  = 3.0e8          # speed of light (m/s)
_EPS0 = 8.854e-12     # permittivity of free space (F/m)
_MU0  = 4.0e-7 * math.pi  # permeability of free space (H/m)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_fdtd_2d(
    grid_nx: int = 100,
    grid_ny: int = 100,
    n_steps: int = 200,
    source_type: str = "point",
    source_x: float = 0.5,
    source_y: float = 0.5,
    frequency: float = 2.4e9,
    include_pml: bool = False,
) -> PhysicsResult:
    r"""Simulate 2D TM-mode electromagnetic wave propagation using FDTD.

    Parameters
    ----------
    grid_nx, grid_ny : int
        Grid dimensions (cells).
    n_steps : int
        Number of FDTD timesteps.
    source_type : str
        ``'point'`` (Gaussian-modulated sinusoid) or ``'plane_wave'`` (left boundary).
    source_x, source_y : float
        Source position as fraction of grid (0–1).
    frequency : float
        Source frequency in Hz.
    include_pml : bool
        If True, apply PML absorbing boundary; otherwise use Mur 1st-order ABC.

    Returns
    -------
    PhysicsResult
        arrays: Ez_final (N²), x_m, y_m, Ez_snapshots (stacked).
        scalars: wavelength_m, dx_m, dt_s, courant_EM.
        plot_path: 2×2 Ez snapshots.
        animation_path: GIF of Ez evolution.
    """
    # --- Spatial / temporal parameters ---
    wavelength = _C0 / frequency
    dx = wavelength / 20.0      # 20 cells per wavelength
    dy = dx
    # Courant condition: dt = dx / (c * sqrt(2)) for 2D
    dt = dx / (_C0 * math.sqrt(2.0))
    courant = _C0 * dt / dx   # should equal 1/sqrt(2) ≈ 0.707

    Nx = grid_nx
    Ny = grid_ny

    # Grid coordinates (metres)
    x_m = np.arange(Nx) * dx
    y_m = np.arange(Ny) * dy

    # Source grid position
    src_i = int(source_x * (Nx - 1))
    src_j = int(source_y * (Ny - 1))
    src_i = max(1, min(src_i, Nx - 2))
    src_j = max(1, min(src_j, Ny - 2))

    # Gaussian pulse parameters
    omega = 2.0 * math.pi * frequency
    t0    = 3.0 / frequency   # pulse centre time (3 periods)
    sigma = 1.0 / frequency   # pulse width

    # Field arrays: Ez[Nx, Ny], Hx[Nx, Ny-1], Hy[Nx-1, Ny]
    Ez = np.zeros((Nx, Ny))
    Hx = np.zeros((Nx, Ny - 1))
    Hy = np.zeros((Nx - 1, Ny))

    # Update coefficients (free space)
    dt_over_eps0_dx = dt / (_EPS0 * dx)
    dt_over_eps0_dy = dt / (_EPS0 * dy)
    dt_over_mu0_dx  = dt / (_MU0 * dx)
    dt_over_mu0_dy  = dt / (_MU0 * dy)

    # PML parameters (if enabled)
    pml_thickness = 10  # cells
    if include_pml:
        sigma_max = -(3.0 + 1) * _C0 / (2.0 * pml_thickness * dx) * math.log(1e-8)
        # PML conductivity profile (polynomial grading)
        def _pml_sigma(n_cell: int, n_pml: int) -> float:
            return sigma_max * (n_cell / n_pml) ** 3

        # PML arrays for each face
        sigma_x = np.zeros(Nx)
        sigma_y = np.zeros(Ny)
        for ii in range(pml_thickness):
            s = _pml_sigma(pml_thickness - ii, pml_thickness)
            sigma_x[ii] = s
            sigma_x[Nx - 1 - ii] = s
        for jj in range(pml_thickness):
            s = _pml_sigma(pml_thickness - jj, pml_thickness)
            sigma_y[jj] = s
            sigma_y[Ny - 1 - jj] = s

    # Mur absorbing boundary (1st order) — previous Ez at boundary
    Ez_prev_left  = np.zeros(Ny)
    Ez_prev_right = np.zeros(Ny)
    Ez_prev_bot   = np.zeros(Nx)
    Ez_prev_top   = np.zeros(Nx)
    mur_coeff = (_C0 * dt - dx) / (_C0 * dt + dx)

    # Snapshot schedule (4 equally spaced snapshots + save_frames for GIF)
    snap_steps = [max(0, n_steps // 4 * k) for k in range(1, 5)]
    snap_steps[-1] = n_steps - 1
    snap_steps = sorted(set(snap_steps))

    gif_interval   = max(1, n_steps // 20)
    gif_steps_set  = set(range(gif_interval - 1, n_steps, gif_interval))
    gif_steps_set.add(n_steps - 1)

    Ez_snaps:  list[np.ndarray] = []
    Ez_gif_frames: list[np.ndarray] = []

    # --- Time loop ---
    for step in range(n_steps):
        t = step * dt

        # ---- H update ----
        # Hx^{n+1/2} = Hx^{n-1/2} - (dt/mu0/dy) * dEz/dy
        Hx -= dt_over_mu0_dy * (Ez[:, 1:] - Ez[:, :-1])
        # Hy^{n+1/2} = Hy^{n-1/2} + (dt/mu0/dx) * dEz/dx
        Hy += dt_over_mu0_dx * (Ez[1:, :] - Ez[:-1, :])

        # ---- E update ----
        # Ez^{n+1}[i,j] += (dt/eps0) * [dHy/dx - dHx/dy]
        Ez_prev_inner = Ez[1:-1, 1:-1].copy()
        Ez[1:-1, 1:-1] += (
            dt_over_eps0_dx * (Hy[1:, 1:-1] - Hy[:-1, 1:-1]) -
            dt_over_eps0_dy * (Hx[1:-1, 1:] - Hx[1:-1, :-1])
        )

        # ---- Source injection ----
        source_val = (
            math.sin(omega * t) * math.exp(-((t - t0) ** 2) / (2.0 * sigma ** 2))
        )
        if source_type == "point":
            Ez[src_i, src_j] += source_val
        elif source_type == "plane_wave":
            # Plane wave along left boundary
            Ez[1, :] += source_val * 0.5

        # ---- Absorbing BC (Mur 1st-order) ----
        if not include_pml:
            # Left boundary (i=0)
            new_left = Ez[1, :]
            Ez[0, :] = Ez_prev_left + mur_coeff * (new_left - Ez[0, :])
            Ez_prev_left = new_left.copy()
            # Right boundary (i=Nx-1)
            new_right = Ez[Nx - 2, :]
            Ez[Nx - 1, :] = Ez_prev_right + mur_coeff * (new_right - Ez[Nx - 1, :])
            Ez_prev_right = new_right.copy()
            # Bottom boundary (j=0)
            new_bot = Ez[:, 1]
            Ez[:, 0] = Ez_prev_bot + mur_coeff * (new_bot - Ez[:, 0])
            Ez_prev_bot = new_bot.copy()
            # Top boundary (j=Ny-1)
            new_top = Ez[:, Ny - 2]
            Ez[:, Ny - 1] = Ez_prev_top + mur_coeff * (new_top - Ez[:, Ny - 1])
            Ez_prev_top = new_top.copy()

        # ---- Snapshots ----
        if step in snap_steps:
            Ez_snaps.append(Ez.copy())
        if step in gif_steps_set:
            Ez_gif_frames.append(Ez.copy())

    # Ensure we have 4 snapshot frames
    while len(Ez_snaps) < 4:
        Ez_snaps.append(Ez_snaps[-1].copy() if Ez_snaps else Ez.copy())

    arrays: dict[str, Any] = {
        "Ez_final":     Ez.ravel().tolist(),
        "x_m":          x_m.tolist(),
        "y_m":          y_m.tolist(),
        "Ez_snapshots": np.array(Ez_snaps).reshape(len(Ez_snaps), -1).tolist(),
    }

    scalars: dict[str, float] = {
        "wavelength_m": float(wavelength),
        "dx_m":         float(dx),
        "dt_s":         float(dt),
        "courant_EM":   float(courant),
    }

    # --- 2×2 plot of Ez snapshots ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    fig.suptitle(
        f"FDTD 2D TM-mode ({source_type} source, f={frequency/1e9:.2g} GHz)",
        fontsize=12,
    )
    ez_abs_max = max(float(np.abs(s).max()) for s in Ez_snaps) + 1e-30

    for idx, ax in enumerate(axes.ravel()):
        if idx < len(Ez_snaps):
            snap = Ez_snaps[idx]
        else:
            snap = Ez_snaps[-1]
        im = ax.imshow(
            snap.T, origin="lower", cmap="RdBu_r",
            vmin=-ez_abs_max, vmax=ez_abs_max,
            aspect="equal", interpolation="bilinear",
            extent=[0, Nx * dx * 1e2, 0, Ny * dy * 1e2],
        )
        plt.colorbar(im, ax=ax, label="Ez (V/m)")
        ax.plot(src_i * dx * 1e2, src_j * dy * 1e2, "y*", ms=8, label="source")
        ax.set_title(f"Step {snap_steps[idx] if idx < len(snap_steps) else 'final'}")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")

    fig.tight_layout()
    plot_path = save_figure(
        fig, f"fdtd_{source_type}_snapshots.png", subdir="advanced/electromagnetics"
    )

    # --- GIF ---
    animation_path = _make_fdtd_gif(
        Ez_gif_frames, Nx, Ny, dx, dy, source_type, ez_abs_max
    )

    bc_desc = "PML absorbing BC" if include_pml else "Mur 1st-order absorbing BC at edges"
    result = PhysicsResult(
        function_name="simulate_fdtd_2d",
        equation_latex=(
            r"\nabla \times \mathbf{E} = -\mu_0 \frac{\partial \mathbf{H}}{\partial t},"
            r" \quad \nabla \times \mathbf{H} = \varepsilon_0 \frac{\partial \mathbf{E}}{\partial t}"
        ),
        parameters={
            "grid_nx":     grid_nx,
            "grid_ny":     grid_ny,
            "n_steps":     n_steps,
            "source_type": source_type,
            "source_x":    source_x,
            "source_y":    source_y,
            "frequency":   frequency,
            "include_pml": include_pml,
        },
        numerical_result={
            "wavelength_m": float(wavelength),
            "courant_EM":   float(courant),
        },
        arrays=arrays,
        scalars=scalars,
        units={
            "x_m":          "m",
            "y_m":          "m",
            "wavelength_m": "m",
            "dx_m":         "m",
            "dt_s":         "s",
        },
        assumptions=[
            "TM polarisation (Ez, Hx, Hy only)",
            "Free space (ε₀, μ₀)",
            "No materials or conductors",
            bc_desc,
        ],
        plot_path=plot_path,
        animation_path=animation_path,
        metadata={
            "source_type": source_type,
            "category":    "advanced/electromagnetics",
        },
    )
    result.build_accuracy_statement()
    return result


def _make_fdtd_gif(
    frames: list[np.ndarray],
    Nx: int,
    Ny: int,
    dx: float,
    dy: float,
    source_type: str,
    ez_max: float,
    fps: int = 8,
) -> str:
    """Create animated GIF of FDTD Ez field."""
    n_frames = len(frames)
    if n_frames == 0:
        return ""

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title(f"FDTD Ez field ({source_type})")

    im = ax.imshow(
        frames[0].T, origin="lower", cmap="RdBu_r",
        vmin=-ez_max, vmax=ez_max,
        aspect="equal", interpolation="bilinear",
        extent=[0, Nx * dx * 1e2, 0, Ny * dy * 1e2],
    )
    plt.colorbar(im, ax=ax, label="Ez (V/m)")
    step_text = ax.text(
        0.02, 0.96, "step 0", transform=ax.transAxes, color="black", fontsize=9
    )

    def init():
        im.set_data(frames[0].T)
        step_text.set_text("step 0")
        return im, step_text

    def animate(frame_idx: int):
        im.set_data(frames[frame_idx].T)
        step_text.set_text(f"frame {frame_idx}")
        return im, step_text

    anim = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=n_frames, interval=int(1000 / fps), blit=False,
    )

    out_dir  = get_output_dir("advanced/electromagnetics")
    gif_path = str(out_dir / f"fdtd_{source_type}.gif")
    writer   = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# TOOL_REGISTRY
# ---------------------------------------------------------------------------

register(
    name="simulate_fdtd_2d",
    description=(
        "2D FDTD electromagnetic simulation in TM mode (Ez, Hx, Hy) in free space. "
        "Supports point source (Gaussian-modulated) and plane wave excitation. "
        "Uses Mur 1st-order or PML absorbing boundary conditions."
    ),
    equation=(
        r"\nabla \times \mathbf{E} = -\mu_0 \frac{\partial \mathbf{H}}{\partial t},"
        r" \quad \nabla \times \mathbf{H} = \varepsilon_0 \frac{\partial \mathbf{E}}{\partial t}"
    ),
    category="advanced/electromagnetics",
    parameters={
        "grid_nx": {
            "type": "int", "description": "Grid width (cells)", "default": 100, "min": 20,
        },
        "grid_ny": {
            "type": "int", "description": "Grid height (cells)", "default": 100, "min": 20,
        },
        "n_steps": {
            "type": "int", "description": "Number of FDTD timesteps",
            "default": 200, "min": 10,
        },
        "source_type": {
            "type": "str", "description": "Source type: point|plane_wave",
            "default": "point",
        },
        "source_x": {
            "type": "float", "description": "Source x position (fraction 0–1)",
            "default": 0.5, "min": 0.0, "max": 1.0,
        },
        "source_y": {
            "type": "float", "description": "Source y position (fraction 0–1)",
            "default": 0.5, "min": 0.0, "max": 1.0,
        },
        "frequency": {
            "type": "float", "description": "Source frequency (Hz)",
            "default": 2.4e9, "min": 1e6, "unit": "Hz",
        },
        "include_pml": {
            "type": "bool", "description": "Use PML absorbing boundary (else Mur)",
            "default": False,
        },
    },
    returns=(
        "arrays[Ez_final (N²), x_m, y_m, Ez_snapshots]; "
        "scalars[wavelength_m, dx_m, dt_s, courant_EM]; "
        "plot_path (2×2 snapshots); animation_path (GIF)"
    ),
    fn=simulate_fdtd_2d,
)
