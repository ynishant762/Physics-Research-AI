"""
Statistical Physics Simulations — physics_engine.simulations.statistical
=========================================================================

Monte Carlo and stochastic simulations:

    simulate_ising_model     — 2D Ising model with Metropolis algorithm
    simulate_random_walk     — 1D/2D/3D random walk with multiple step distributions
    simulate_brownian_motion — Continuous-time Brownian diffusion (Langevin equation)
"""

from __future__ import annotations

from typing import Optional, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy import stats

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, save_csv, get_output_dir
from physics_engine._registry import register


# ---------------------------------------------------------------------------
# 1. simulate_ising_model
# ---------------------------------------------------------------------------

def simulate_ising_model(
    N: int = 20,
    J: float = 1.0,
    T_values: Optional[List[float]] = None,
    n_steps: int = 10000,
    seed: int = 42,
    algorithm: str = "metropolis",
) -> PhysicsResult:
    """Simulate the 2D Ising model on an N×N lattice using the Metropolis algorithm.

    Hamiltonian: H = -J·Σ_{<i,j>} σᵢσⱼ  (sum over nearest neighbours, σ = ±1)

    For each temperature in T_values, run n_steps sweeps (each sweep = N² flip attempts),
    discard the first n_steps//4 sweeps as thermalisation, then measure observables.

    Phase transition expected near T_c ≈ 2.269 J/k_B (thermodynamic limit).
    Finite-size effects on N=20 shift the measured T_c to ~2.1-2.4.
    """
    rng = np.random.default_rng(seed)

    if T_values is None:
        T_values = list(np.linspace(0.5, 5.0, 30))

    T_arr = np.array(T_values, dtype=float)
    n_T = len(T_arr)
    n_therm = n_steps // 4          # thermalisation sweeps to discard
    n_measure = n_steps - n_therm   # measurement sweeps

    mag_arr = np.zeros(n_T)
    energy_arr = np.zeros(n_T)
    suscept_arr = np.zeros(n_T)
    spec_heat_arr = np.zeros(n_T)

    T_c_expected = 2.0 / np.log(1.0 + np.sqrt(2.0))  # ≈ 2.2692...

    def _total_energy(lattice: np.ndarray) -> float:
        """Compute total energy E = -J·Σ σᵢ σⱼ using vectorised roll."""
        right = np.roll(lattice, -1, axis=1)
        down = np.roll(lattice, -1, axis=0)
        return float(-J * np.sum(lattice * right + lattice * down))

    for t_idx, T in enumerate(T_arr):
        # Initialise lattice — all +1 for low T, random for high T
        if T < T_c_expected:
            lattice = np.ones((N, N), dtype=np.int8)
        else:
            lattice = rng.choice([-1, 1], size=(N, N)).astype(np.int8)

        # --- Metropolis sweeps ---
        # We collect M and E after thermalisation
        M_samples: list[float] = []
        E_samples: list[float] = []

        # Pre-compute current energy (to update incrementally is complex; we
        # measure per sweep for accuracy)
        beta = 1.0 / T

        for sweep in range(n_steps):
            # One sweep = N² flip attempts
            # Vectorised approach: pick N² random sites, process sequentially
            rows = rng.integers(0, N, size=N * N)
            cols = rng.integers(0, N, size=N * N)

            for k in range(N * N):
                i, j = int(rows[k]), int(cols[k])
                spin = int(lattice[i, j])
                # Nearest-neighbour sum (periodic BCs)
                nb_sum = (
                    int(lattice[(i - 1) % N, j])
                    + int(lattice[(i + 1) % N, j])
                    + int(lattice[i, (j - 1) % N])
                    + int(lattice[i, (j + 1) % N])
                )
                delta_E = 2.0 * J * spin * nb_sum
                if delta_E < 0.0 or rng.random() < np.exp(-beta * delta_E):
                    lattice[i, j] = -spin

            # Measure after thermalisation
            if sweep >= n_therm:
                m = float(np.abs(np.sum(lattice))) / (N * N)
                e = _total_energy(lattice) / (N * N)
                M_samples.append(m)
                E_samples.append(e)

        M_arr = np.array(M_samples)
        E_arr_samples = np.array(E_samples)

        mag_arr[t_idx] = float(np.mean(M_arr))
        energy_arr[t_idx] = float(np.mean(E_arr_samples))
        # Susceptibility: χ = N²·(⟨M²⟩ - ⟨M⟩²) / T
        suscept_arr[t_idx] = float(N * N * (np.mean(M_arr ** 2) - np.mean(M_arr) ** 2) / T)
        # Specific heat: C = (⟨E²⟩ - ⟨E⟩²) / T²
        # E here is per-spin, so variance needs N² factor
        e_total_samples = E_arr_samples * N * N
        spec_heat_arr[t_idx] = float(
            (np.mean(e_total_samples ** 2) - np.mean(e_total_samples) ** 2) / (T ** 2 * N * N)
        )

    # Detect T_c as temperature of peak susceptibility
    t_c_idx = int(np.argmax(suscept_arr))
    T_c_measured = float(T_arr[t_c_idx])
    T_c_error = abs(T_c_measured - T_c_expected) / T_c_expected

    scalars = {
        "T_critical_measured": T_c_measured,
        "T_critical_expected": float(T_c_expected),
        "T_critical_error": float(T_c_error),
    }

    arrays_dict = {
        "T": T_arr.tolist(),
        "magnetisation": mag_arr.tolist(),
        "energy_per_spin": energy_arr.tolist(),
        "susceptibility": suscept_arr.tolist(),
        "specific_heat": spec_heat_arr.tolist(),
    }

    metadata = {
        "lattice_size": N,
        "n_steps": n_steps,
        "algorithm": algorithm,
        "thermalisation_sweeps": n_therm,
    }

    # --- Plots ---
    subdir = "statistical/ising"
    plot_path = _plot_ising_observables(T_arr, mag_arr, energy_arr, suscept_arr,
                                        spec_heat_arr, T_c_measured, subdir)

    # --- Lattice snapshot near T_c ---
    lattice_snap = _run_ising_to_snapshot(N, J, T_c_measured, n_steps, rng)
    snap_path = _plot_ising_lattice(lattice_snap, T_c_measured, subdir)

    # --- GIF animation near T_c ---
    gif_path = _make_ising_gif(N, J, T_c_measured, n_steps, seed=seed + 1, subdir=subdir)

    result = PhysicsResult(
        function_name="simulate_ising_model",
        equation_latex=r"H = -J\sum_{\langle i,j\rangle}\sigma_i\sigma_j, \quad \sigma_i \in \{-1, +1\}",
        parameters={
            "N": N, "J": J, "T_values": T_values,
            "n_steps": n_steps, "seed": seed, "algorithm": algorithm,
        },
        numerical_result={
            "T_critical_measured": T_c_measured,
            "T_critical_expected": float(T_c_expected),
            "T_critical_error": float(T_c_error),
        },
        arrays=arrays_dict,
        scalars=scalars,
        units={
            "T": "J/k_B", "J": "energy", "magnetisation": "dimensionless",
            "energy_per_spin": "J", "susceptibility": "dimensionless",
            "specific_heat": "k_B",
        },
        assumptions=[
            "2D Ising model on N×N periodic lattice",
            "Metropolis Monte Carlo algorithm",
            "k_B = 1 (natural units)",
            "Finite-size effects shift T_c from thermodynamic limit (2.269)",
        ],
        plot_path=plot_path,
        animation_path=gif_path,
        metadata=metadata,
    )
    result.build_accuracy_statement()
    return result


def _plot_ising_observables(
    T_arr, mag_arr, energy_arr, suscept_arr, spec_heat_arr,
    T_c_measured, subdir,
) -> str:
    """Create a 2×2 subplot of Ising observables vs temperature."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("2D Ising Model — Observables vs Temperature", fontsize=13)

    labels = [
        (axes[0, 0], mag_arr, "|M|", "Magnetisation |M|", "b"),
        (axes[0, 1], energy_arr, "E/N²", "Energy per Spin", "r"),
        (axes[1, 0], suscept_arr, "χ", "Magnetic Susceptibility χ", "g"),
        (axes[1, 1], spec_heat_arr, "C", "Specific Heat C", "m"),
    ]

    for ax, data, ylabel, title, color in labels:
        ax.plot(T_arr, data, f"{color}-o", ms=3, lw=1.5)
        ax.axvline(T_c_measured, color="k", ls="--", lw=1.2,
                   label=f"T_c = {T_c_measured:.3f}")
        ax.axvline(2.269, color="gray", ls=":", lw=1.0, label="T_c (∞) = 2.269")
        ax.set_xlabel("Temperature T (J/k_B)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return save_figure(fig, "ising_observables.png", subdir=subdir)


def _run_ising_to_snapshot(N, J, T, n_steps, rng) -> np.ndarray:
    """Run n_steps Metropolis sweeps and return the final lattice."""
    lattice = rng.choice([-1, 1], size=(N, N)).astype(np.int8)
    beta = 1.0 / T
    for _ in range(n_steps):
        rows = rng.integers(0, N, size=N * N)
        cols = rng.integers(0, N, size=N * N)
        for k in range(N * N):
            i, j = int(rows[k]), int(cols[k])
            spin = int(lattice[i, j])
            nb_sum = (
                int(lattice[(i - 1) % N, j]) + int(lattice[(i + 1) % N, j])
                + int(lattice[i, (j - 1) % N]) + int(lattice[i, (j + 1) % N])
            )
            delta_E = 2.0 * J * spin * nb_sum
            if delta_E < 0.0 or rng.random() < np.exp(-beta * delta_E):
                lattice[i, j] = -spin
    return lattice


def _plot_ising_lattice(lattice: np.ndarray, T: float, subdir: str) -> str:
    """Save a colour-coded lattice snapshot (blue=+1, red=-1)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    # Map +1 → 1, -1 → 0 for imshow
    display = (lattice + 1) // 2
    ax.imshow(display, cmap="bwr_r", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"Ising Lattice at T = {T:.3f} (blue=+1, red=-1)")
    ax.axis("off")
    fig.tight_layout()
    return save_figure(fig, "ising_lattice_snapshot.png", subdir=subdir)


def _make_ising_gif(
    N: int, J: float, T: float, n_steps: int,
    seed: int, subdir: str, n_frames: int = 20, fps: int = 4,
) -> str:
    """Animate Ising lattice evolution at temperature T. Returns GIF path."""
    rng = np.random.default_rng(seed)
    lattice = rng.choice([-1, 1], size=(N, N)).astype(np.int8)
    beta = 1.0 / T

    sweeps_per_frame = max(n_steps // (4 * n_frames), 1)

    frames_data = []
    for _ in range(n_frames):
        for _ in range(sweeps_per_frame):
            rows = rng.integers(0, N, size=N * N)
            cols = rng.integers(0, N, size=N * N)
            for k in range(N * N):
                i, j = int(rows[k]), int(cols[k])
                spin = int(lattice[i, j])
                nb_sum = (
                    int(lattice[(i - 1) % N, j]) + int(lattice[(i + 1) % N, j])
                    + int(lattice[i, (j - 1) % N]) + int(lattice[i, (j + 1) % N])
                )
                delta_E = 2.0 * J * spin * nb_sum
                if delta_E < 0.0 or rng.random() < np.exp(-beta * delta_E):
                    lattice[i, j] = -spin
        frames_data.append(((lattice + 1) // 2).copy())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axis("off")
    img = ax.imshow(frames_data[0], cmap="bwr_r", vmin=0, vmax=1,
                    interpolation="nearest", animated=True)
    ax.set_title(f"Ising Model at T = {T:.3f}")

    def _update(frame_idx):
        img.set_data(frames_data[frame_idx])
        return (img,)

    anim = animation.FuncAnimation(
        fig, _update, frames=n_frames,
        interval=int(1000 / fps), blit=True,
    )

    out_dir = get_output_dir(subdir)
    gif_path = str(out_dir / "ising_evolution.gif")
    writer = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# 2. simulate_random_walk
# ---------------------------------------------------------------------------

def simulate_random_walk(
    dimensions: int = 2,
    n_steps: int = 10000,
    n_walkers: int = 100,
    seed: int = 42,
    step_distribution: str = "uniform",
) -> PhysicsResult:
    """Simulate random walks in 1D, 2D, or 3D and measure mean-squared displacement.

    Step distributions:
        'uniform'  — step = ±1 in each dimension
        'gaussian' — step ~ N(0, 1) in each dimension
        'levy'     — step from Lévy stable distribution (α=1.5, scipy.stats.levy_stable)

    The diffusion exponent α is fitted from MSD ~ t^α in log-log space.
    """
    rng = np.random.default_rng(seed)

    if dimensions not in (1, 2, 3):
        raise ValueError(f"dimensions must be 1, 2, or 3; got {dimensions}")
    if step_distribution not in ("uniform", "gaussian", "levy"):
        raise ValueError(f"step_distribution must be 'uniform', 'gaussian', or 'levy'")

    # Pre-generate all steps: shape (n_walkers, n_steps, dimensions)
    shape = (n_walkers, n_steps, dimensions)

    if step_distribution == "uniform":
        steps = rng.choice([-1.0, 1.0], size=shape)
    elif step_distribution == "gaussian":
        steps = rng.standard_normal(size=shape)
    else:  # levy
        # scipy levy_stable: alpha=1.5, beta=0 (symmetric)
        levy_samples = stats.levy_stable.rvs(
            alpha=1.5, beta=0.0,
            size=(n_walkers * n_steps * dimensions),
            random_state=int(rng.integers(0, 2 ** 31)),
        )
        steps = levy_samples.reshape(shape)

    # Cumulative positions: shape (n_walkers, n_steps+1, dimensions)
    positions = np.zeros((n_walkers, n_steps + 1, dimensions))
    positions[:, 1:, :] = np.cumsum(steps, axis=1)

    # MSD at each time step t: mean over walkers of |r(t) - r(0)|²
    disp = positions - positions[:, 0:1, :]  # (n_walkers, n_steps+1, dims)
    sq_disp = np.sum(disp ** 2, axis=2)       # (n_walkers, n_steps+1)
    msd = np.mean(sq_disp, axis=0)            # (n_steps+1,)

    t_arr = np.arange(n_steps + 1, dtype=float)

    # Fit MSD ~ t^alpha in log-log space (skip t=0)
    t_fit = t_arr[1:]
    msd_fit = msd[1:]
    log_t = np.log(t_fit)
    log_msd = np.log(np.maximum(msd_fit, 1e-300))

    # Linear fit: log(MSD) = alpha * log(t) + log(D_eff * 2)
    coeffs = np.polyfit(log_t, log_msd, 1)
    alpha_fit = float(coeffs[0])
    D_eff = float(np.exp(coeffs[1]) / 2.0)

    # Theoretical MSD (normal diffusion, unit step variance)
    if step_distribution == "uniform":
        step_var = 1.0   # each ±1 step has variance 1
    elif step_distribution == "gaussian":
        step_var = 1.0   # N(0,1)
    else:
        step_var = float(np.var(steps.ravel()[:10000]))  # estimate from data

    msd_theory = 2.0 * D_eff * t_arr   # use fitted D for best comparison line

    msd_final = float(msd[-1])
    theoretical_msd_final = float(dimensions * step_var * n_steps)

    arrays_dict = {
        "t": t_arr.tolist(),
        "msd": msd.tolist(),
        "msd_theory": msd_theory.tolist(),
    }

    # First walker trajectory (for 2D / 3D)
    if dimensions >= 2:
        arrays_dict["trajectory_x"] = positions[0, :, 0].tolist()
        arrays_dict["trajectory_y"] = positions[0, :, 1].tolist()
    if dimensions == 3:
        arrays_dict["trajectory_z"] = positions[0, :, 2].tolist()

    scalars = {
        "diffusion_exponent_alpha": alpha_fit,
        "diffusion_coefficient": D_eff,
        "msd_final": msd_final,
        "theoretical_msd_final": theoretical_msd_final,
        "msd_ratio": msd_final / theoretical_msd_final if theoretical_msd_final > 0 else float("nan"),
    }

    # --- Plots ---
    subdir = "statistical/random_walk"
    plot_path = _plot_random_walk(
        t_arr, msd, msd_theory, alpha_fit, D_eff,
        dimensions, positions, step_distribution, subdir,
    )

    result = PhysicsResult(
        function_name="simulate_random_walk",
        equation_latex=r"\langle r^2(t)\rangle = 2D t^\alpha",
        parameters={
            "dimensions": dimensions, "n_steps": n_steps,
            "n_walkers": n_walkers, "seed": seed,
            "step_distribution": step_distribution,
        },
        numerical_result={
            "diffusion_exponent_alpha": alpha_fit,
            "diffusion_coefficient": D_eff,
            "msd_final": msd_final,
        },
        arrays=arrays_dict,
        scalars=scalars,
        units={"t": "steps", "msd": "units²"},
        assumptions=[
            "Independent steps (Markovian process)",
            f"{n_walkers} independent walkers averaged",
            "Each step has zero mean and unit variance per dimension (for uniform/Gaussian)",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


def _plot_random_walk(
    t_arr, msd, msd_theory, alpha, D_eff,
    dimensions, positions, step_distribution, subdir,
) -> str:
    """Create a 2-panel figure: MSD log-log + trajectory (2D). Returns path."""
    n_panels = 2 if dimensions >= 2 else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    ax_msd = axes[0]
    t_pos = t_arr[1:]
    msd_pos = msd[1:]
    ax_msd.loglog(t_pos, msd_pos, "b-", lw=1.5, alpha=0.8, label="MSD (simulated)")
    ax_msd.loglog(t_pos, msd_theory[1:], "r--", lw=1.5, label=f"2D·t (D={D_eff:.3f})")
    # Reference slope α=1 line
    ax_msd.loglog(t_pos, t_pos, "k:", lw=1.0, label="α=1 (normal diffusion)")
    ax_msd.set_xlabel("Steps t")
    ax_msd.set_ylabel("MSD")
    ax_msd.set_title(
        f"MSD vs t — {step_distribution.capitalize()} steps\n"
        f"Fitted α = {alpha:.3f}"
    )
    ax_msd.legend(fontsize=8)
    ax_msd.grid(True, alpha=0.3, which="both")

    if dimensions >= 2:
        ax_traj = axes[1]
        x_traj = positions[0, :, 0]
        y_traj = positions[0, :, 1]
        ax_traj.plot(x_traj, y_traj, "b-", lw=0.5, alpha=0.6)
        ax_traj.plot(x_traj[0], y_traj[0], "go", ms=8, label="Start")
        ax_traj.plot(x_traj[-1], y_traj[-1], "rs", ms=8, label="End")
        ax_traj.set_xlabel("x")
        ax_traj.set_ylabel("y")
        ax_traj.set_title("2D Trajectory (first walker)")
        ax_traj.legend(fontsize=8)
        ax_traj.set_aspect("equal", adjustable="datalim")
        ax_traj.grid(True, alpha=0.3)

    fig.suptitle(
        f"Random Walk — {dimensions}D, {step_distribution} steps", fontsize=12
    )
    fig.tight_layout()
    return save_figure(fig, "random_walk.png", subdir=subdir)


# ---------------------------------------------------------------------------
# 3. simulate_brownian_motion
# ---------------------------------------------------------------------------

def simulate_brownian_motion(
    n_particles: int = 50,
    t_max: float = 1.0,
    dt: float = 0.001,
    D: float = 0.01,
    seed: int = 42,
) -> PhysicsResult:
    """Simulate 2D Brownian motion (overdamped Langevin equation).

    Langevin: dx/dt = η(t),  ⟨η(t)η(t')⟩ = 2D·δ(t-t')
    Discrete:  x(t+dt) = x(t) + √(2D·dt) · N(0,1)

    Einstein relation for 2D: MSD = 4D·t
    The diffusion coefficient D is recovered from a linear fit of MSD vs t.
    """
    rng = np.random.default_rng(seed)

    n_time = int(round(t_max / dt))
    t_arr = np.linspace(0.0, t_max, n_time + 1)

    # Particle positions: shape (n_particles, n_time+1, 2)
    positions = np.zeros((n_particles, n_time + 1, 2))
    noise_scale = np.sqrt(2.0 * D * dt)

    # Propagate in chunks for efficiency
    noise = rng.standard_normal(size=(n_particles, n_time, 2)) * noise_scale
    positions[:, 1:, :] = np.cumsum(noise, axis=1)

    # MSD: ensemble average of |r(t)|²  (started at origin)
    sq_disp = np.sum(positions ** 2, axis=2)   # (n_particles, n_time+1)
    msd = np.mean(sq_disp, axis=0)             # (n_time+1,)

    # Einstein relation: MSD = 4D·t
    msd_theory = 4.0 * D * t_arr

    # Fit D_measured from linear regression: MSD = slope * t (skip t=0)
    t_fit = t_arr[1:]
    msd_fit = msd[1:]
    slope, intercept, r_value, p_value, std_err = stats.linregress(t_fit, msd_fit)
    D_measured = float(slope / 4.0)   # MSD = 4D*t => D = slope/4

    error_vs_analytical = abs(D_measured - D) / D

    arrays_dict = {
        "t": t_arr.tolist(),
        "msd": msd.tolist(),
        "msd_theory": msd_theory.tolist(),
    }

    scalars = {
        "D_measured": D_measured,
        "D_input": float(D),
    }

    # --- Plots ---
    subdir = "statistical/brownian"
    plot_path = _plot_brownian(t_arr, msd, msd_theory, D, D_measured, positions, subdir)

    result = PhysicsResult(
        function_name="simulate_brownian_motion",
        equation_latex=(
            r"\frac{d\mathbf{r}}{dt} = \boldsymbol{\eta}(t), "
            r"\quad \langle\eta_i(t)\eta_j(t')\rangle = 2D\delta_{ij}\delta(t-t')"
        ),
        parameters={
            "n_particles": n_particles, "t_max": t_max,
            "dt": dt, "D": D, "seed": seed,
        },
        numerical_result={"D_measured": D_measured, "D_input": D},
        arrays=arrays_dict,
        scalars=scalars,
        units={
            "t": "s", "D": "m²/s", "msd": "m²",
        },
        analytical_value={"D_analytical": D, "msd_law": "4*D*t"},
        error_vs_analytical=float(error_vs_analytical),
        assumptions=[
            "Overdamped Langevin dynamics (no inertia)",
            "2D free diffusion (no confinement or interactions)",
            "Gaussian white noise",
            "Particles start at origin",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


def _plot_brownian(
    t_arr, msd, msd_theory, D_input, D_measured, positions, subdir,
) -> str:
    """Create a 2-panel: MSD vs t + 5 sample 2D trajectories."""
    fig, (ax_msd, ax_traj) = plt.subplots(1, 2, figsize=(13, 5))

    ax_msd.plot(t_arr, msd, "b-", lw=1.5, label="Simulated MSD")
    ax_msd.plot(t_arr, msd_theory, "r--", lw=1.5,
                label=f"4D·t  (D={D_input:.4f})")
    ax_msd.set_xlabel("Time t (s)")
    ax_msd.set_ylabel("MSD (m²)")
    ax_msd.set_title(
        f"Brownian Motion MSD\n"
        f"D_input={D_input:.4f}, D_measured={D_measured:.4f}"
    )
    ax_msd.legend(fontsize=9)
    ax_msd.grid(True, alpha=0.3)

    n_show = min(5, positions.shape[0])
    colors = plt.cm.tab10(np.linspace(0, 0.9, n_show))
    for p_idx in range(n_show):
        x = positions[p_idx, :, 0]
        y = positions[p_idx, :, 1]
        ax_traj.plot(x, y, lw=0.6, alpha=0.7, color=colors[p_idx],
                     label=f"P{p_idx + 1}")
        ax_traj.plot(x[0], y[0], "o", ms=5, color=colors[p_idx])
        ax_traj.plot(x[-1], y[-1], "s", ms=5, color=colors[p_idx])

    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.set_title("2D Brownian Trajectories (5 particles)")
    ax_traj.set_aspect("equal", adjustable="datalim")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.legend(fontsize=7, loc="upper left")

    fig.suptitle("Brownian Motion Simulation", fontsize=12)
    fig.tight_layout()
    return save_figure(fig, "brownian_motion.png", subdir=subdir)


# ---------------------------------------------------------------------------
# TOOL_REGISTRY — register all three functions
# ---------------------------------------------------------------------------

register(
    name="simulate_ising_model",
    description=(
        "Simulate the 2D Ising model on an N×N periodic lattice using the Metropolis "
        "Monte Carlo algorithm; measures magnetisation, energy, susceptibility, and "
        "specific heat across temperatures to detect the ferromagnetic phase transition."
    ),
    equation=r"H = -J\sum_{\langle i,j\rangle}\sigma_i\sigma_j, \quad \sigma_i \in \{-1, +1\}",
    category="simulations/statistical",
    parameters={
        "N": {"type": "int", "description": "Lattice size (N×N)", "default": 20, "min": 4},
        "J": {"type": "float", "description": "Coupling constant", "default": 1.0, "unit": "energy"},
        "T_values": {
            "type": "array",
            "description": "List of temperatures to simulate. Default: linspace(0.5, 5.0, 30)",
            "default": None,
        },
        "n_steps": {
            "type": "int",
            "description": "Total Monte Carlo sweeps per temperature",
            "default": 10000, "min": 100,
        },
        "seed": {"type": "int", "description": "RNG seed", "default": 42},
        "algorithm": {
            "type": "str",
            "description": "Monte Carlo algorithm ('metropolis')",
            "default": "metropolis",
        },
    },
    returns=(
        "arrays['T','magnetisation','energy_per_spin','susceptibility','specific_heat'], "
        "scalars['T_critical_measured','T_critical_expected','T_critical_error'], "
        "metadata['lattice_size','n_steps'], plot_path, animation_path"
    ),
    fn=simulate_ising_model,
)

register(
    name="simulate_random_walk",
    description=(
        "Simulate random walks in 1D, 2D, or 3D with uniform, Gaussian, or Lévy step "
        "distributions; measures mean-squared displacement and fits the diffusion exponent α."
    ),
    equation=r"\langle r^2(t)\rangle = 2D t^\alpha",
    category="simulations/statistical",
    parameters={
        "dimensions": {
            "type": "int", "description": "Spatial dimensions (1, 2, or 3)",
            "default": 2, "min": 1, "max": 3,
        },
        "n_steps": {
            "type": "int", "description": "Number of steps per walker",
            "default": 10000, "min": 10,
        },
        "n_walkers": {
            "type": "int", "description": "Number of independent walkers",
            "default": 100, "min": 1,
        },
        "seed": {"type": "int", "description": "RNG seed", "default": 42},
        "step_distribution": {
            "type": "str",
            "description": "Step distribution: 'uniform', 'gaussian', or 'levy'",
            "default": "uniform",
        },
    },
    returns=(
        "arrays['t','msd','msd_theory','trajectory_x','trajectory_y' (2D/3D)], "
        "scalars['diffusion_exponent_alpha','diffusion_coefficient','msd_final',"
        "'theoretical_msd_final','msd_ratio'], plot_path"
    ),
    fn=simulate_random_walk,
)

register(
    name="simulate_brownian_motion",
    description=(
        "Simulate 2D Brownian motion via the overdamped Langevin equation; "
        "recovers the diffusion coefficient from ensemble MSD and validates "
        "against the Einstein relation MSD = 4D·t."
    ),
    equation=(
        r"\frac{d\mathbf{r}}{dt} = \boldsymbol{\eta}(t), "
        r"\quad \langle\eta_i(t)\eta_j(t')\rangle = 2D\delta_{ij}\delta(t-t')"
    ),
    category="simulations/statistical",
    parameters={
        "n_particles": {
            "type": "int", "description": "Number of Brownian particles",
            "default": 50, "min": 1,
        },
        "t_max": {
            "type": "float", "description": "Total simulation time",
            "default": 1.0, "min": 1e-4, "unit": "s",
        },
        "dt": {
            "type": "float", "description": "Time step",
            "default": 0.001, "min": 1e-8, "unit": "s",
        },
        "D": {
            "type": "float", "description": "Diffusion coefficient",
            "default": 0.01, "min": 1e-10, "unit": "m²/s",
        },
        "seed": {"type": "int", "description": "RNG seed", "default": 42},
    },
    returns=(
        "arrays['t','msd','msd_theory'], "
        "scalars['D_measured','D_input'], "
        "error_vs_analytical = |D_measured - D_input| / D_input, plot_path"
    ),
    fn=simulate_brownian_motion,
)
