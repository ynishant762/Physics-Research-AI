"""
Computational Physics — Lennard-Jones Molecular Dynamics (2D)
=============================================================

Velocity Verlet integration of N particles interacting via the
Lennard-Jones potential, with optional Berendsen thermostat.

LJ units:  ε = σ = m = 1,  τ = σ√(m/ε) = 1

Public API
----------
    simulate_md   — run the MD simulation and return diagnostics
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, get_output_dir
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Lennard-Jones force + energy
# ---------------------------------------------------------------------------

def _lj_force_energy(pos: np.ndarray, box: float, cutoff: float
                     ) -> tuple[np.ndarray, float, float]:
    """
    Compute forces and potential energy for all pairs, with cutoff shift.

    Parameters
    ----------
    pos    : (N, 2) positions
    box    : periodic box side length
    cutoff : r_cut in LJ units

    Returns
    -------
    forces : (N, 2)
    PE     : total potential energy
    virial : virial sum Σ r·F (for pressure)
    """
    N = pos.shape[0]
    forces = np.zeros_like(pos)
    PE = 0.0
    virial = 0.0

    # Potential at cutoff (for shift)
    rc2 = cutoff ** 2
    rc6 = rc2 ** 3
    v_cut = 4.0 * (1.0 / rc6 ** 2 - 1.0 / rc6)

    for i in range(N - 1):
        for j in range(i + 1, N):
            dr = pos[i] - pos[j]
            # Minimum image convention
            dr -= box * np.round(dr / box)
            r2 = np.dot(dr, dr)
            if r2 < rc2 and r2 > 1e-12:
                r2i = 1.0 / r2
                r6i = r2i ** 3
                f_mag = 48.0 * r2i * r6i * (r6i - 0.5)
                f_vec = f_mag * dr
                forces[i] += f_vec
                forces[j] -= f_vec
                PE += 4.0 * r6i * (r6i - 1.0) - v_cut
                virial += f_mag * r2  # Σ r·F = Σ |F|·r² (virial)

    return forces, PE, virial


def _lj_force_energy_vectorised(pos: np.ndarray, box: float, cutoff: float
                                ) -> tuple[np.ndarray, float, float]:
    """Vectorised version for larger systems."""
    N = pos.shape[0]
    forces = np.zeros_like(pos)
    PE = 0.0
    virial = 0.0

    rc2 = cutoff ** 2
    rc6 = rc2 ** 3
    v_cut = 4.0 * (1.0 / rc6 ** 2 - 1.0 / rc6)

    # Build all pair differences at once
    # dx[i,j] = pos[i] - pos[j]
    dr = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N,N,2)
    dr -= box * np.round(dr / box)
    r2 = np.sum(dr ** 2, axis=-1)  # (N,N)

    # Upper triangle mask
    mask = np.triu(np.ones((N, N), dtype=bool), k=1)
    pair_mask = mask & (r2 < rc2) & (r2 > 1e-12)

    r2_p = r2[pair_mask]
    dr_p = dr[pair_mask]  # (n_pairs, 2)

    if len(r2_p) > 0:
        r2i = 1.0 / r2_p
        r6i = r2i ** 3
        f_mag = 48.0 * r2i * r6i * (r6i - 0.5)
        f_vec = f_mag[:, np.newaxis] * dr_p  # (n_pairs, 2)
        PE = float(np.sum(4.0 * r6i * (r6i - 1.0) - v_cut))
        virial = float(np.sum(f_mag * r2_p))

        i_idx, j_idx = np.where(pair_mask)
        np.add.at(forces, i_idx, f_vec)
        np.add.at(forces, j_idx, -f_vec)

    return forces, PE, virial


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def _init_positions(n_particles: int, box_size: float, rng: np.random.Generator
                    ) -> np.ndarray:
    """Place particles on a square grid inside the box."""
    side = int(np.ceil(np.sqrt(n_particles)))
    spacing = box_size / side
    pos = []
    for i in range(side):
        for j in range(side):
            if len(pos) < n_particles:
                pos.append([
                    (i + 0.5) * spacing,
                    (j + 0.5) * spacing,
                ])
    return np.array(pos[:n_particles], dtype=float)


def _maxwell_boltzmann_velocities(n_particles: int, temperature: float,
                                  rng: np.random.Generator) -> np.ndarray:
    """Sample velocities from Maxwell-Boltzmann, zero net momentum."""
    vel = rng.normal(0.0, np.sqrt(temperature), size=(n_particles, 2))
    vel -= vel.mean(axis=0)  # Remove net drift
    # Rescale to exact temperature: KE = N_dim * N * T / 2
    ke = 0.5 * np.sum(vel ** 2)
    target_ke = temperature * n_particles  # (N_dim=2, so N_dim/2 = 1)
    vel *= np.sqrt(target_ke / ke) if ke > 0 else 1.0
    return vel


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def simulate_md(
    n_particles: int = 20,
    box_size: float = 5.0,
    temperature: float = 1.0,
    dt: float = 0.005,
    n_steps: int = 2000,
    seed: int = 42,
    cutoff: float = 2.5,
    thermostat: bool = False,
    tau_therm: float = 0.1,
) -> PhysicsResult:
    """
    Lennard-Jones Molecular Dynamics in 2D using velocity Verlet.

    LJ units: ε = σ = m = 1.

    Parameters
    ----------
    n_particles  : number of particles
    box_size     : simulation box side length (in σ)
    temperature  : target/initial temperature (in ε/k_B)
    dt           : timestep (in τ = σ√(m/ε))
    n_steps      : total integration steps
    seed         : RNG seed for reproducibility
    cutoff       : interaction cutoff radius (in σ)
    thermostat   : apply Berendsen thermostat
    tau_therm    : thermostat relaxation time (in τ)
    """
    rng = np.random.default_rng(seed)
    N = n_particles
    N_dim = 2
    V = box_size ** 2

    pos = _init_positions(N, box_size, rng)
    vel = _maxwell_boltzmann_velocities(N, temperature, rng)

    # Use vectorised force calc
    forces, PE, virial = _lj_force_energy_vectorised(pos, box_size, cutoff)

    # Diagnostic storage (every 10 steps)
    diag_stride = max(1, min(10, n_steps // 50))
    n_diag = n_steps // diag_stride + 1
    t_arr = np.zeros(n_diag)
    KE_arr = np.zeros(n_diag)
    PE_arr = np.zeros(n_diag)
    E_arr = np.zeros(n_diag)
    T_arr = np.zeros(n_diag)
    P_arr = np.zeros(n_diag)

    # Frame storage for animation
    n_frames = min(20, n_steps)
    frame_stride = max(1, n_steps // n_frames)
    frame_positions = []

    def _record(idx: int, step: int):
        ke = 0.5 * np.sum(vel ** 2)
        t_inst = 2 * ke / (N_dim * N)
        t_arr[idx] = step * dt
        KE_arr[idx] = ke
        PE_arr[idx] = PE
        E_arr[idx] = ke + PE
        T_arr[idx] = t_inst
        P_arr[idx] = (N * t_inst + virial / (N_dim * V)) / V

    # Record initial state
    _record(0, 0)
    diag_idx = 1

    if n_steps > 0:
        frame_positions.append(pos.copy())

    for step in range(1, n_steps + 1):
        # Velocity Verlet: half-step velocity update
        vel += 0.5 * dt * forces

        # Position update with PBC
        pos += dt * vel
        pos = pos % box_size

        # Recompute forces
        forces, PE, virial = _lj_force_energy_vectorised(pos, box_size, cutoff)

        # Second half-step velocity update
        vel += 0.5 * dt * forces

        # Berendsen thermostat
        if thermostat:
            ke = 0.5 * np.sum(vel ** 2)
            T_curr = 2 * ke / (N_dim * N) if ke > 0 else 1e-10
            lam = np.sqrt(1.0 + dt / tau_therm * (temperature / T_curr - 1.0))
            vel *= lam

        # Record diagnostics
        if step % diag_stride == 0 and diag_idx < n_diag:
            _record(diag_idx, step)
            diag_idx += 1

        # Store frame
        if step % frame_stride == 0 and len(frame_positions) < n_frames:
            frame_positions.append(pos.copy())

    # Trim arrays
    t_arr = t_arr[:diag_idx]
    KE_arr = KE_arr[:diag_idx]
    PE_arr = PE_arr[:diag_idx]
    E_arr = E_arr[:diag_idx]
    T_arr = T_arr[:diag_idx]
    P_arr = P_arr[:diag_idx]

    mean_T = float(np.mean(T_arr))
    std_T = float(np.std(T_arr))
    mean_P = float(np.mean(P_arr))

    E_init = E_arr[0]
    E_final = E_arr[-1]
    energy_drift = float(abs(E_final - E_init) / abs(E_init)) if abs(E_init) > 1e-12 else 0.0

    # ---- Plot: 2×2 figure ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"LJ MD ({N} particles, box={box_size}σ, T={temperature}ε/kB)", fontsize=12)

    ax_pos, ax_e, ax_t, ax_p = axes.ravel()

    # Particle positions (final frame)
    ax_pos.scatter(pos[:, 0], pos[:, 1], s=20, c='steelblue', edgecolors='k', linewidths=0.3)
    ax_pos.set_xlim(0, box_size)
    ax_pos.set_ylim(0, box_size)
    ax_pos.set_aspect('equal')
    ax_pos.set_title("Final particle positions")
    ax_pos.set_xlabel("x (σ)")
    ax_pos.set_ylabel("y (σ)")

    # Energy vs time
    ax_e.plot(t_arr, KE_arr, label="KE", color='tomato')
    ax_e.plot(t_arr, PE_arr, label="PE", color='steelblue')
    ax_e.plot(t_arr, E_arr, label="E_total", color='k', linewidth=1.5)
    ax_e.set_xlabel("t (τ)")
    ax_e.set_ylabel("Energy (ε)")
    ax_e.set_title("Energy vs time")
    ax_e.legend(fontsize=8)
    ax_e.grid(True, alpha=0.35)

    # Temperature vs time
    ax_t.plot(t_arr, T_arr, color='darkorange')
    ax_t.axhline(temperature, color='gray', linestyle='--', label=f"T_target={temperature}")
    ax_t.set_xlabel("t (τ)")
    ax_t.set_ylabel("T (ε/kB)")
    ax_t.set_title("Temperature vs time")
    ax_t.legend(fontsize=8)
    ax_t.grid(True, alpha=0.35)

    # Pressure vs time
    ax_p.plot(t_arr, P_arr, color='purple')
    ax_p.set_xlabel("t (τ)")
    ax_p.set_ylabel("P (ε/σ²)")
    ax_p.set_title("Pressure vs time")
    ax_p.grid(True, alpha=0.35)

    plt.tight_layout()
    subdir = "computational_physics/md"
    plot_path = save_figure(fig, f"md_N{N}_T{temperature}.png", subdir=subdir)

    # ---- Animation (GIF) ----
    anim_path = None
    if len(frame_positions) >= 2:
        try:
            fig_anim, ax_anim = plt.subplots(figsize=(5, 5))
            ax_anim.set_xlim(0, box_size)
            ax_anim.set_ylim(0, box_size)
            ax_anim.set_aspect('equal')
            ax_anim.set_title(f"LJ MD — N={N} particles")
            scat = ax_anim.scatter([], [], s=20, c='steelblue', edgecolors='k', linewidths=0.3)

            def init_anim():
                scat.set_offsets(np.empty((0, 2)))
                return (scat,)

            def update_anim(frame_idx):
                fp = frame_positions[frame_idx]
                scat.set_offsets(fp)
                return (scat,)

            anim = animation.FuncAnimation(
                fig_anim, update_anim,
                frames=len(frame_positions),
                init_func=init_anim,
                blit=True,
            )
            gif_path = get_output_dir(subdir) / f"md_N{N}_T{temperature}.gif"
            anim.save(str(gif_path), writer='pillow', fps=5)
            plt.close(fig_anim)
            anim_path = str(gif_path)
        except Exception:
            anim_path = None

    arrays: dict = {
        "t": t_arr.tolist(),
        "KE": KE_arr.tolist(),
        "PE": PE_arr.tolist(),
        "E_total": E_arr.tolist(),
        "T_measured": T_arr.tolist(),
    }
    if N <= 20:
        arrays["final_x"] = pos[:, 0].tolist()
        arrays["final_y"] = pos[:, 1].tolist()

    scalars = {
        "mean_temperature": mean_T,
        "temperature_std": std_T,
        "mean_pressure": mean_P,
        "energy_drift": energy_drift,
    }

    therm_str = "Berendsen thermostat active" if thermostat else "NVE ensemble (no thermostat)"
    result = PhysicsResult(
        function_name="simulate_md",
        equation_latex=r"V(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right]",
        parameters=dict(
            n_particles=n_particles, box_size=box_size, temperature=temperature,
            dt=dt, n_steps=n_steps, seed=seed, cutoff=cutoff,
            thermostat=thermostat, tau_therm=tau_therm,
        ),
        numerical_result={"mean_T": mean_T, "mean_P": mean_P, "energy_drift": energy_drift},
        arrays=arrays,
        scalars=scalars,
        plot_path=plot_path,
        animation_path=anim_path,
        assumptions=[
            "LJ units (ε=σ=m=1)",
            "2D simulation only",
            "Cutoff at 2.5σ",
            therm_str,
        ],
        metadata={"n_particles": N, "box_size": box_size, "temperature": temperature},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

register(
    name="simulate_md",
    description="2D Lennard-Jones Molecular Dynamics with velocity Verlet integration.",
    equation=r"V(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right]",
    category="computational_physics/md",
    parameters={
        "n_particles": {"type": "int", "description": "Number of particles", "default": 20, "min": 2},
        "box_size": {"type": "float", "description": "Box side length in σ", "default": 5.0, "min": 1.0},
        "temperature": {"type": "float", "description": "Temperature in ε/kB", "default": 1.0, "min": 0.01},
        "dt": {"type": "float", "description": "Timestep in LJ time units", "default": 0.005, "min": 1e-5},
        "n_steps": {"type": "int", "description": "Number of integration steps", "default": 2000, "min": 1},
        "seed": {"type": "int", "description": "RNG seed", "default": 42},
        "cutoff": {"type": "float", "description": "LJ cutoff radius in σ", "default": 2.5, "min": 1.0},
        "thermostat": {"type": "bool", "description": "Enable Berendsen thermostat", "default": False},
        "tau_therm": {"type": "float", "description": "Thermostat relaxation time", "default": 0.1, "min": 1e-3},
    },
    returns="PhysicsResult with t, KE, PE, E_total, T_measured arrays; mean_temperature, energy_drift scalars",
    fn=simulate_md,
)
