"""
Quantum Mechanics Simulations — physics_engine.simulations.quantum
==================================================================

Analytical and numerical quantum mechanics:

    solve_infinite_square_well    — particle in a box, analytical eigenstates
    solve_quantum_harmonic_oscillator — QHO, analytical Hermite-function states
    solve_quantum_tunneling       — rectangular barrier transmission coefficient
    simulate_wavepacket           — Gaussian wavepacket via split-operator (FFT)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.special import hermite, factorial

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, save_csv, get_output_dir
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------

HBAR = 1.0545718e-34   # J·s
M_E  = 9.10938e-31     # kg  (electron mass)
EV   = 1.60218e-19     # J per eV
AMU  = 1.66054e-27     # kg per atomic mass unit


# ---------------------------------------------------------------------------
# 1. solve_infinite_square_well
# ---------------------------------------------------------------------------

def solve_infinite_square_well(
    L_nm: float = 1.0,
    n_levels: int = 5,
    mass_amu: float = 1.0,
) -> PhysicsResult:
    """Analytical eigenstates of a 1-D infinite square well (particle in a box).

    psi_n(x) = sqrt(2/L) * sin(n*pi*x/L),  n = 1, 2, ...
    E_n = n^2 * pi^2 * hbar^2 / (2 * m * L^2)
    """
    L_m = L_nm * 1e-9
    mass_kg = mass_amu * AMU

    # Spatial grid (100 points inside the well)
    n_x = 100
    x_m = np.linspace(0.0, L_m, n_x)
    x_nm = x_m * 1e9

    # Pre-factor for energy eigenvalues
    E_prefactor = (math.pi ** 2 * HBAR ** 2) / (2.0 * mass_kg * L_m ** 2)

    energies_eV: list[float] = []
    arrays: dict[str, list] = {"x_nm": x_nm.tolist()}
    scalars: dict[str, float] = {}

    max_norm_dev = 0.0
    dx = x_m[1] - x_m[0]

    for n in range(1, n_levels + 1):
        E_n_J = n ** 2 * E_prefactor
        E_n_eV = E_n_J / EV
        energies_eV.append(E_n_eV)
        scalars[f"E_{n}_eV"] = E_n_eV

        psi_n = math.sqrt(2.0 / L_m) * np.sin(n * math.pi * x_m / L_m)
        prob_n = psi_n ** 2

        # Normalisation check: int |psi|^2 dx should equal 1
        norm = float(np.trapezoid(prob_n, x_m))
        max_norm_dev = max(max_norm_dev, abs(norm - 1.0))

        arrays[f"psi_{n}"] = psi_n.tolist()
        arrays[f"prob_{n}"] = prob_n.tolist()

    scalars["zero_point_energy_eV"] = scalars["E_1_eV"]

    # --- Plot: wavefunctions offset vertically by energy ---
    subdir = "quantum/infinite_square_well"
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(
        rf"Infinite Square Well  (L={L_nm:.3g} nm, mass={mass_amu:.3g} amu)",
        fontsize=12,
    )

    ax_psi = axes[0]
    ax_prob = axes[1]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_levels))

    for n in range(1, n_levels + 1):
        E_n_eV = scalars[f"E_{n}_eV"]
        psi_n = np.array(arrays[f"psi_{n}"])
        prob_n = np.array(arrays[f"prob_{n}"])
        c = colors[n - 1]
        scale = 0.4 * E_n_eV  # vertical scale factor for visibility

        ax_psi.plot(
            x_nm,
            E_n_eV + psi_n / (np.max(np.abs(psi_n)) + 1e-30) * scale,
            color=c,
            lw=1.8,
            label=rf"$\psi_{n}$  (E={E_n_eV:.2f} eV)",
        )
        ax_psi.axhline(E_n_eV, color=c, ls="--", lw=0.8, alpha=0.5)

        ax_prob.plot(
            x_nm,
            E_n_eV + prob_n / (np.max(prob_n) + 1e-30) * scale,
            color=c,
            lw=1.8,
            label=rf"$|\psi_{n}|^2$",
        )
        ax_prob.axhline(E_n_eV, color=c, ls="--", lw=0.8, alpha=0.5)

    ax_psi.set_xlabel("x (nm)")
    ax_psi.set_ylabel("Energy (eV)")
    ax_psi.set_title("Wavefunctions (offset by energy)")
    ax_psi.legend(fontsize=7)
    ax_psi.grid(True, alpha=0.3)

    ax_prob.set_xlabel("x (nm)")
    ax_prob.set_ylabel("Energy (eV)")
    ax_prob.set_title("Probability densities (offset by energy)")
    ax_prob.legend(fontsize=7)
    ax_prob.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = save_figure(fig, "infinite_square_well.png", subdir=subdir)

    result = PhysicsResult(
        function_name="solve_infinite_square_well",
        equation_latex=(
            r"E_n = \frac{n^2\pi^2\hbar^2}{2mL^2}, "
            r"\quad \psi_n(x)=\sqrt{\frac{2}{L}}\sin\!\left(\frac{n\pi x}{L}\right)"
        ),
        parameters={
            "L_nm": L_nm,
            "n_levels": n_levels,
            "mass_amu": mass_amu,
        },
        numerical_result=energies_eV,
        arrays=arrays,
        scalars=scalars,
        units={
            "x_nm": "nm",
            "E_n_eV": "eV",
            "psi_n": "m^-1/2",
            "prob_n": "m^-1",
        },
        error_estimate=max_norm_dev,
        error_vs_analytical=None,
        assumptions=[
            "Infinite potential walls at x=0 and x=L",
            "1D particle in a box",
            "Time-independent Schrödinger equation",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 2. solve_quantum_harmonic_oscillator
# ---------------------------------------------------------------------------

def solve_quantum_harmonic_oscillator(
    omega_thz: float = 10.0,
    n_levels: int = 5,
    mass_amu: float = 1.0,
) -> PhysicsResult:
    """Analytical eigenstates of the 1-D quantum harmonic oscillator.

    E_n = (n + 1/2) * hbar * omega,  n = 0, 1, 2, ...
    psi_n(x) = N_n * H_n(xi) * exp(-xi^2/2),  xi = x / x0
    """
    omega_rad_s = omega_thz * 1e12 * 2.0 * math.pi
    mass_kg = mass_amu * AMU

    # Characteristic length
    x0 = math.sqrt(HBAR / (mass_kg * omega_rad_s))

    # Grid: -5*x0 to 5*x0, 200 points
    n_x = 200
    x_m = np.linspace(-5.0 * x0, 5.0 * x0, n_x)
    x_nm = x_m * 1e9
    xi = x_m / x0   # dimensionless coordinate

    # Potential V(x) = 1/2 * m * omega^2 * x^2
    V_J = 0.5 * mass_kg * omega_rad_s ** 2 * x_m ** 2
    V_eV = V_J / EV

    hbar_omega_eV = HBAR * omega_rad_s / EV
    zero_point_eV = 0.5 * hbar_omega_eV

    arrays: dict[str, list] = {
        "x_nm": x_nm.tolist(),
        "V_eV": V_eV.tolist(),
    }
    scalars: dict[str, float] = {
        "zero_point_energy_eV": zero_point_eV,
        "level_spacing_eV": hbar_omega_eV,
    }

    energies_eV: list[float] = []
    max_norm_dev = 0.0
    dx = x_m[1] - x_m[0]

    # Normalisation prefactor: (m*omega/(pi*hbar))^(1/4)
    norm_prefactor = (mass_kg * omega_rad_s / (math.pi * HBAR)) ** 0.25

    for n in range(n_levels):
        E_n_J = (n + 0.5) * HBAR * omega_rad_s
        E_n_eV = E_n_J / EV
        energies_eV.append(E_n_eV)
        scalars[f"E_{n}_eV"] = E_n_eV

        # Hermite polynomial H_n(xi)
        Hn = hermite(n)
        H_vals = Hn(xi)

        # Normalisation factor: 1 / sqrt(2^n * n!)
        norm_factor = 1.0 / math.sqrt(2 ** n * float(factorial(n, exact=True)))
        psi_n = norm_prefactor * norm_factor * H_vals * np.exp(-0.5 * xi ** 2)
        prob_n = psi_n ** 2

        # Normalisation check
        norm = float(np.trapezoid(prob_n, x_m))
        max_norm_dev = max(max_norm_dev, abs(norm - 1.0))

        arrays[f"psi_{n}"] = psi_n.tolist()
        arrays[f"prob_{n}"] = prob_n.tolist()

    # Classical turning points for each level: E_n = 1/2 m omega^2 x_tp^2
    # => x_tp = sqrt(2*E_n / (m*omega^2))
    turning_points: list[float] = []
    for n in range(n_levels):
        E_n_J = (n + 0.5) * HBAR * omega_rad_s
        x_tp = math.sqrt(2.0 * E_n_J / (mass_kg * omega_rad_s ** 2))
        turning_points.append(x_tp * 1e9)  # in nm
    arrays["classical_turning_points_nm"] = turning_points

    # --- Plot ---
    subdir = "quantum/harmonic_oscillator"
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(
        rf"Quantum Harmonic Oscillator  ($\omega$={omega_thz:.3g} THz, mass={mass_amu:.3g} amu)",
        fontsize=12,
    )

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, n_levels))
    ax_psi = axes[0]
    ax_prob = axes[1]

    ax_psi.plot(x_nm, V_eV, "k-", lw=2.0, label="V(x)", alpha=0.5)
    ax_prob.plot(x_nm, V_eV, "k-", lw=2.0, label="V(x)", alpha=0.5)

    for n in range(n_levels):
        E_n_eV = scalars[f"E_{n}_eV"]
        psi_n = np.array(arrays[f"psi_{n}"])
        prob_n = np.array(arrays[f"prob_{n}"])
        c = colors[n]
        scale = 0.4 * hbar_omega_eV

        ax_psi.plot(
            x_nm,
            E_n_eV + psi_n / (np.max(np.abs(psi_n)) + 1e-30) * scale,
            color=c, lw=1.8,
            label=rf"$\psi_{n}$  E={E_n_eV:.2f} eV",
        )
        ax_psi.axhline(E_n_eV, color=c, ls="--", lw=0.8, alpha=0.5)
        # Classical turning points
        xtp_nm = turning_points[n]
        ax_psi.axvline(xtp_nm, color=c, ls=":", lw=0.8, alpha=0.5)
        ax_psi.axvline(-xtp_nm, color=c, ls=":", lw=0.8, alpha=0.5)

        ax_prob.plot(
            x_nm,
            E_n_eV + prob_n / (np.max(prob_n) + 1e-30) * scale,
            color=c, lw=1.8,
            label=rf"$|\psi_{n}|^2$",
        )
        ax_prob.axhline(E_n_eV, color=c, ls="--", lw=0.8, alpha=0.5)

    ax_psi.set_xlabel("x (nm)")
    ax_psi.set_ylabel("Energy (eV)")
    ax_psi.set_title("Wavefunctions (offset by energy)")
    ax_psi.legend(fontsize=7)
    ax_psi.grid(True, alpha=0.3)

    ax_prob.set_xlabel("x (nm)")
    ax_prob.set_ylabel("Energy (eV)")
    ax_prob.set_title("Probability densities (offset by energy)")
    ax_prob.legend(fontsize=7)
    ax_prob.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = save_figure(fig, "harmonic_oscillator.png", subdir=subdir)

    result = PhysicsResult(
        function_name="solve_quantum_harmonic_oscillator",
        equation_latex=(
            r"E_n = \left(n+\frac{1}{2}\right)\hbar\omega, "
            r"\quad \hat{H}\psi_n = E_n\psi_n"
        ),
        parameters={
            "omega_thz": omega_thz,
            "n_levels": n_levels,
            "mass_amu": mass_amu,
        },
        numerical_result=energies_eV,
        arrays=arrays,
        scalars=scalars,
        units={
            "x_nm": "nm",
            "E_n_eV": "eV",
            "V_eV": "eV",
            "zero_point_energy_eV": "eV",
            "level_spacing_eV": "eV",
        },
        error_estimate=max_norm_dev,
        error_vs_analytical=None,
        assumptions=[
            "Harmonic (quadratic) potential",
            "1D quantum harmonic oscillator",
            "Exact analytical eigenfunctions",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 3. solve_quantum_tunneling
# ---------------------------------------------------------------------------

def solve_quantum_tunneling(
    V0_eV: float = 5.0,
    barrier_width_nm: float = 0.5,
    E_range_eV: Optional[np.ndarray] = None,
    mass_amu: float = 1.0,
) -> PhysicsResult:
    """Transmission coefficient T(E) for a 1-D rectangular potential barrier.

    For E < V0:
        T = [1 + V0^2 * sinh^2(kappa*a) / (4*E*(V0-E))]^(-1)
        kappa = sqrt(2*m*(V0-E)) / hbar

    For E > V0:
        T = [1 + V0^2 * sin^2(kp*a) / (4*E*(E-V0))]^(-1)
        kp = sqrt(2*m*(E-V0)) / hbar

    For E == V0:
        T = [1 + m*a^2*V0/(2*hbar^2)]^(-1)
    """
    V0_J = V0_eV * EV
    a = barrier_width_nm * 1e-9
    mass_kg = mass_amu * AMU

    if E_range_eV is None:
        E_range_eV = np.linspace(0.1, 2.0 * V0_eV, 200)

    E_arr_J = np.asarray(E_range_eV) * EV

    T_quantum = np.zeros(len(E_arr_J))
    T_classical = np.zeros(len(E_arr_J))

    for i, E_J in enumerate(E_arr_J):
        E_eV = E_J / EV
        if E_J < V0_J:
            kappa = math.sqrt(2.0 * mass_kg * (V0_J - E_J)) / HBAR
            ka = kappa * a
            sinh_ka = math.sinh(ka)
            denom = 1.0 + (V0_J ** 2 * sinh_ka ** 2) / (4.0 * E_J * (V0_J - E_J))
            T_quantum[i] = 1.0 / denom
            T_classical[i] = 0.0
        elif abs(E_J - V0_J) < 1e-30 * V0_J:
            # E exactly at V0: limiting form
            T_quantum[i] = 1.0 / (1.0 + mass_kg * a ** 2 * V0_J / (2.0 * HBAR ** 2))
            T_classical[i] = 1.0
        else:
            # E > V0
            kp = math.sqrt(2.0 * mass_kg * (E_J - V0_J)) / HBAR
            kpa = kp * a
            sin_kpa = math.sin(kpa)
            denom = 1.0 + (V0_J ** 2 * sin_kpa ** 2) / (4.0 * E_J * (E_J - V0_J))
            T_quantum[i] = 1.0 / denom
            T_classical[i] = 1.0

    E_range_arr = np.asarray(E_range_eV)

    # Scalar: T at E = V0/2
    E_half_J = 0.5 * V0_J
    kappa_half = math.sqrt(2.0 * mass_kg * 0.5 * V0_J) / HBAR
    sinh_half = math.sinh(kappa_half * a)
    T_at_half = 1.0 / (
        1.0 + (V0_J ** 2 * sinh_half ** 2) / (4.0 * E_half_J * 0.5 * V0_J)
    )

    # Scalar: E where T = 0.5 (below V0, if it exists)
    # Search for T = 0.5 crossing below V0
    below_mask = E_range_arr < V0_eV
    T_below = T_quantum[below_mask]
    E_below = E_range_arr[below_mask]
    E_at_T_half: Optional[float] = None
    if len(T_below) > 1:
        for j in range(len(T_below) - 1):
            if (T_below[j] - 0.5) * (T_below[j + 1] - 0.5) <= 0.0:
                # Linear interpolation
                frac = (0.5 - T_below[j]) / (T_below[j + 1] - T_below[j] + 1e-300)
                E_at_T_half = float(E_below[j] + frac * (E_below[j + 1] - E_below[j]))
                break

    scalars: dict[str, float] = {
        "T_at_V0_over_2": float(T_at_half),
    }
    if E_at_T_half is not None:
        scalars["E_at_T_half_eV"] = E_at_T_half

    # --- Plot ---
    subdir = "quantum/tunneling"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(E_range_arr, T_quantum, "b-", lw=2.0, label="T (quantum)")
    ax.semilogy(E_range_arr, np.where(T_classical > 0, T_classical, np.nan),
                "r--", lw=1.8, label="T (classical)")
    ax.axvline(V0_eV, color="gray", ls=":", lw=1.5, label=f"E = V₀ = {V0_eV:.2g} eV")
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Transmission coefficient T")
    ax.set_title(
        rf"Quantum Tunneling  (V₀={V0_eV:.3g} eV, a={barrier_width_nm:.3g} nm)"
    )
    ax.set_ylim(bottom=1e-30)
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    plot_path = save_figure(fig, "tunneling.png", subdir=subdir)

    result = PhysicsResult(
        function_name="solve_quantum_tunneling",
        equation_latex=(
            r"T = \left[1 + \frac{V_0^2\sinh^2(\kappa a)}{4E(V_0-E)}\right]^{-1}, "
            r"\quad \kappa = \frac{\sqrt{2m(V_0-E)}}{\hbar}"
        ),
        parameters={
            "V0_eV": V0_eV,
            "barrier_width_nm": barrier_width_nm,
            "mass_amu": mass_amu,
        },
        numerical_result=T_quantum.tolist(),
        arrays={
            "E_eV": E_range_arr.tolist(),
            "T_quantum": T_quantum.tolist(),
            "T_classical": T_classical.tolist(),
        },
        scalars=scalars,
        units={
            "E_eV": "eV",
            "V0_eV": "eV",
            "barrier_width_nm": "nm",
        },
        assumptions=[
            "1D rectangular potential barrier",
            "Plane wave incident from left",
            "No reflection from far boundaries",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 4. simulate_wavepacket
# ---------------------------------------------------------------------------

def simulate_wavepacket(
    x_range_nm: float = 20.0,
    k0_invnm: float = 5.0,
    sigma_nm: float = 1.0,
    V_type: str = "free",
    V_params: Optional[dict] = None,
    t_max_fs: float = 50.0,
    n_x: int = 500,
    n_t: int = 500,
    mass_amu: float = 1.0,
) -> PhysicsResult:
    """Gaussian wavepacket time-evolution via split-operator (FFT) method.

    Initial state:
        psi(x, 0) = (2*pi*sigma^2)^(-1/4) * exp(i*k0*x) * exp(-x^2 / (4*sigma^2))

    Potential types:
        'free'     — V = 0
        'barrier'  — rectangular,  V_params = {"V0_eV": ..., "width_nm": ...}
        'harmonic' — V = 1/2*m*omega^2*x^2,  V_params = {"omega_thz": ...}
        'step'     — step potential,  V_params = {"V0_eV": ...}
    """
    if V_params is None:
        V_params = {}

    # --- Unit conversions ---
    mass_kg = mass_amu * AMU
    k0_m = k0_invnm * 1e9              # 1/m
    sigma_m = sigma_nm * 1e-9          # m
    x_range_m = x_range_nm * 1e-9     # m
    t_max_s = t_max_fs * 1e-15        # s

    # --- Spatial grid ---
    x_m = np.linspace(-x_range_m / 2.0, x_range_m / 2.0, n_x)
    dx = x_m[1] - x_m[0]

    # --- Momentum grid ---
    k_m = np.fft.fftfreq(n_x, d=dx) * 2.0 * math.pi

    # --- Time step ---
    dt = t_max_s / n_t

    # --- Build potential ---
    V = _build_potential(x_m, V_type, V_params, mass_kg)

    # --- Absorbing boundary (complex absorber) ---
    # Damp wavefunction in the outer 10% of the grid on each side
    absorb_frac = 0.10
    absorb_width = absorb_frac * x_range_m
    x_left = x_m[0] + absorb_width
    x_right = x_m[-1] - absorb_width
    gamma_strength = 50.0  # dimensionless strength
    Gamma = np.zeros(n_x)
    left_mask = x_m < x_left
    right_mask = x_m > x_right
    Gamma[left_mask] = gamma_strength * ((x_left - x_m[left_mask]) / absorb_width) ** 2
    Gamma[right_mask] = gamma_strength * ((x_m[right_mask] - x_right) / absorb_width) ** 2
    # Complex absorbing potential contribution: V_total = V - i * hbar/dt * Gamma
    V_complex = V.astype(complex) - 1j * (HBAR / dt) * Gamma

    # --- Initial Gaussian wavepacket ---
    psi = (
        (2.0 * math.pi * sigma_m ** 2) ** (-0.25)
        * np.exp(1j * k0_m * x_m)
        * np.exp(-(x_m ** 2) / (4.0 * sigma_m ** 2))
    )

    # Normalise numerically
    norm0 = float(np.trapezoid(np.abs(psi) ** 2, x_m))
    psi /= math.sqrt(norm0)

    # --- Propagators ---
    # Half-step potential phase: exp(-i V_complex dt / (2 hbar))
    prop_V_half = np.exp(-1j * V_complex * dt / (2.0 * HBAR))
    # Full kinetic phase: exp(-i hbar k^2 dt / (2m))
    prop_K_full = np.exp(-1j * HBAR * k_m ** 2 * dt / (2.0 * mass_kg))

    # --- Snapshot schedule ---
    snapshot_interval = max(1, n_t // 20)
    snap_steps = list(range(0, n_t + snapshot_interval, snapshot_interval))[:20]

    snapshots_prob: list[np.ndarray] = []
    snap_times_fs: list[float] = []
    norm_history: list[float] = []

    # Save initial state
    snapshots_prob.append(np.abs(psi) ** 2)
    snap_times_fs.append(0.0)
    norm_history.append(float(np.trapezoid(np.abs(psi) ** 2, x_m)))

    next_snap_idx = 1

    # --- Time evolution ---
    for step in range(1, n_t + 1):
        # 1. Half-step potential
        psi = prop_V_half * psi
        # 2. Full kinetic step in k-space
        psi_k = np.fft.fft(psi)
        psi_k = prop_K_full * psi_k
        psi = np.fft.ifft(psi_k)
        # 3. Half-step potential
        psi = prop_V_half * psi

        # Save snapshot
        if next_snap_idx < len(snap_steps) and step == snap_steps[next_snap_idx]:
            prob = np.abs(psi) ** 2
            snapshots_prob.append(prob.copy())
            snap_times_fs.append(step * dt * 1e15)
            norm_history.append(float(np.trapezoid(prob, x_m)))
            next_snap_idx += 1

    # Pad to exactly 20 snapshots if needed
    while len(snapshots_prob) < 20:
        snapshots_prob.append(snapshots_prob[-1].copy())
        snap_times_fs.append(snap_times_fs[-1])
        norm_history.append(norm_history[-1])

    # --- Diagnostics ---
    # Group velocity: track peak position over time
    x_nm_arr = x_m * 1e9
    peak_x0 = float(x_m[np.argmax(snapshots_prob[0])])
    peak_xf = float(x_m[np.argmax(snapshots_prob[-1])])
    elapsed_s = snap_times_fs[-1] * 1e-15
    if elapsed_s > 0:
        measured_vg = (peak_xf - peak_x0) / elapsed_s
    else:
        measured_vg = 0.0

    # Transmission coefficient (barrier case): fraction of final |psi|^2 on x > 0
    transmission: Optional[float] = None
    if V_type == "barrier":
        final_prob = snapshots_prob[-1]
        right_mask_arr = x_m > 0
        if right_mask_arr.any():
            trans = float(np.trapezoid(final_prob[right_mask_arr], x_m[right_mask_arr]))
            transmission = trans

    # --- Assemble arrays dict ---
    arrays: dict[str, list] = {
        "x_nm": x_nm_arr.tolist(),
        "t_fs_snapshots": snap_times_fs,
        "norm_history": norm_history,
    }
    for i, prob in enumerate(snapshots_prob):
        arrays[f"prob_density_{i}"] = prob.tolist()

    if V_type != "free":
        V_eV = V / EV
        arrays["V_eV"] = V_eV.tolist()

    scalars: dict[str, float] = {
        "group_velocity_m_s": float(measured_vg),
    }
    if transmission is not None:
        scalars["transmission_coefficient"] = transmission

    # --- Static 3-panel plot ---
    subdir = "quantum/wavepacket"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        rf"Wavepacket  (V={V_type}, k₀={k0_invnm:.2g}/nm, σ={sigma_nm:.2g} nm)",
        fontsize=11,
    )

    prob_init = snapshots_prob[0]
    prob_final = snapshots_prob[-1]

    axes[0].plot(x_nm_arr, prob_init, "b-", lw=1.8)
    axes[0].set_xlabel("x (nm)")
    axes[0].set_ylabel(r"$|\psi|^2$")
    axes[0].set_title("Initial |ψ|²")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_nm_arr, prob_final, "r-", lw=1.8)
    if V_type != "free":
        V_plot = V / EV
        ax2r = axes[1].twinx()
        ax2r.plot(x_nm_arr, V_plot, "g--", lw=1.2, alpha=0.5, label="V(x)")
        ax2r.set_ylabel("V (eV)", color="g")
    axes[1].set_xlabel("x (nm)")
    axes[1].set_ylabel(r"$|\psi|^2$")
    axes[1].set_title(f"Final |ψ|²  (t={snap_times_fs[-1]:.1f} fs)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(snap_times_fs, norm_history, "m-o", lw=1.8, ms=4)
    axes[2].set_xlabel("t (fs)")
    axes[2].set_ylabel("Norm ∫|ψ|²dx")
    axes[2].set_title("Norm vs time")
    axes[2].set_ylim(0, 1.1)
    axes[2].axhline(1.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = save_figure(fig, "wavepacket.png", subdir=subdir)

    # --- GIF animation ---
    animation_path = _make_wavepacket_gif(
        x_nm_arr, snapshots_prob, snap_times_fs, V if V_type != "free" else None, subdir
    )

    result = PhysicsResult(
        function_name="simulate_wavepacket",
        equation_latex=(
            r"i\hbar\frac{\partial\psi}{\partial t} = "
            r"\left[-\frac{\hbar^2}{2m}\frac{\partial^2}{\partial x^2} + V(x)\right]\psi"
        ),
        parameters={
            "x_range_nm": x_range_nm,
            "k0_invnm": k0_invnm,
            "sigma_nm": sigma_nm,
            "V_type": V_type,
            "V_params": V_params,
            "t_max_fs": t_max_fs,
            "n_x": n_x,
            "n_t": n_t,
            "mass_amu": mass_amu,
        },
        numerical_result={
            "group_velocity_m_s": float(measured_vg),
            "final_norm": float(norm_history[-1]),
        },
        arrays=arrays,
        scalars=scalars,
        units={
            "x_nm": "nm",
            "t_fs_snapshots": "fs",
            "group_velocity_m_s": "m/s",
        },
        assumptions=[
            "Non-relativistic quantum mechanics",
            "1D Schrödinger equation",
            "Split-operator method (2nd order in time)",
        ],
        plot_path=plot_path,
        animation_path=animation_path,
    )
    result.build_accuracy_statement()
    return result


def _build_potential(
    x_m: np.ndarray,
    V_type: str,
    V_params: dict,
    mass_kg: float,
) -> np.ndarray:
    """Return potential array in Joules."""
    V = np.zeros(len(x_m))

    if V_type == "free":
        pass  # V = 0

    elif V_type == "barrier":
        V0_eV = float(V_params.get("V0_eV", 1.0))
        width_nm = float(V_params.get("width_nm", 2.0))
        V0_J = V0_eV * EV
        half_w = width_nm * 1e-9 / 2.0
        mask = np.abs(x_m) <= half_w
        V[mask] = V0_J

    elif V_type == "harmonic":
        omega_thz = float(V_params.get("omega_thz", 1.0))
        omega_rad_s = omega_thz * 1e12 * 2.0 * math.pi
        V = 0.5 * mass_kg * omega_rad_s ** 2 * x_m ** 2

    elif V_type == "step":
        V0_eV = float(V_params.get("V0_eV", 1.0))
        V0_J = V0_eV * EV
        V[x_m >= 0] = V0_J

    else:
        raise ValueError(f"Unknown V_type: '{V_type}'. "
                         "Choose from 'free', 'barrier', 'harmonic', 'step'.")

    return V


def _make_wavepacket_gif(
    x_nm: np.ndarray,
    snapshots: list[np.ndarray],
    times_fs: list[float],
    V_J: Optional[np.ndarray],
    subdir: str,
    fps: int = 5,
) -> str:
    """Create animated GIF of wavepacket |ψ(x,t)|² evolution."""
    n_frames = len(snapshots)
    max_prob = max(float(np.max(p)) for p in snapshots) * 1.1 + 1e-30

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_xlim(float(x_nm[0]), float(x_nm[-1]))
    ax.set_ylim(0, max_prob)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel(r"$|\psi|^2$")
    ax.set_title("Wavepacket evolution")
    ax.grid(True, alpha=0.3)

    if V_J is not None:
        V_eV_plot = V_J / EV
        # Normalise potential for overlay
        ax2 = ax.twinx()
        ax2.plot(x_nm, V_eV_plot, "g--", lw=1.2, alpha=0.5, label="V(x)")
        ax2.set_ylabel("V (eV)", color="g")

    line, = ax.plot([], [], "b-", lw=1.8)
    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=9)

    def init():
        line.set_data([], [])
        time_text.set_text("")
        return line, time_text

    def animate(frame_idx: int):
        line.set_data(x_nm, snapshots[frame_idx])
        time_text.set_text(f"t = {times_fs[frame_idx]:.1f} fs")
        return line, time_text

    anim = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=n_frames, interval=int(1000 / fps), blit=False,
    )

    out_dir = get_output_dir(subdir)
    gif_path = str(out_dir / "wavepacket.gif")
    writer = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# TOOL_REGISTRY
# ---------------------------------------------------------------------------

register(
    name="solve_infinite_square_well",
    description=(
        "Compute analytical eigenstates and energy levels of a 1-D infinite square well "
        "(particle in a box); verifies normalisation numerically."
    ),
    equation=(
        r"E_n = \frac{n^2\pi^2\hbar^2}{2mL^2}, "
        r"\quad \psi_n(x)=\sqrt{\frac{2}{L}}\sin\!\left(\frac{n\pi x}{L}\right)"
    ),
    category="simulations/quantum",
    parameters={
        "L_nm": {
            "type": "float", "description": "Well width", "default": 1.0,
            "min": 0.01, "unit": "nm",
        },
        "n_levels": {
            "type": "int", "description": "Number of energy levels to compute",
            "default": 5, "min": 1, "max": 20,
        },
        "mass_amu": {
            "type": "float", "description": "Particle mass in atomic mass units",
            "default": 1.0, "min": 1e-4, "unit": "amu",
        },
    },
    returns=(
        "numerical_result: list of E_n in eV; "
        "arrays['x_nm','psi_n','prob_n']; "
        "scalars['E_n_eV','zero_point_energy_eV']; "
        "error_estimate = max|norm-1|; plot_path"
    ),
    fn=solve_infinite_square_well,
)

register(
    name="solve_quantum_harmonic_oscillator",
    description=(
        "Compute analytical eigenstates of the 1-D quantum harmonic oscillator using "
        "Hermite polynomials; includes classical turning points and potential overlay."
    ),
    equation=(
        r"E_n = \left(n+\frac{1}{2}\right)\hbar\omega, "
        r"\quad \hat{H}\psi_n = E_n\psi_n"
    ),
    category="simulations/quantum",
    parameters={
        "omega_thz": {
            "type": "float", "description": "Angular frequency", "default": 10.0,
            "min": 0.001, "unit": "THz",
        },
        "n_levels": {
            "type": "int", "description": "Number of energy levels to compute",
            "default": 5, "min": 1, "max": 20,
        },
        "mass_amu": {
            "type": "float", "description": "Particle mass in atomic mass units",
            "default": 1.0, "min": 1e-4, "unit": "amu",
        },
    },
    returns=(
        "numerical_result: list of E_n in eV; "
        "arrays['x_nm','V_eV','psi_n','prob_n','classical_turning_points_nm']; "
        "scalars['E_n_eV','zero_point_energy_eV','level_spacing_eV']; "
        "error_estimate = max|norm-1|; plot_path"
    ),
    fn=solve_quantum_harmonic_oscillator,
)

register(
    name="solve_quantum_tunneling",
    description=(
        "Calculate the quantum mechanical transmission coefficient T(E) for a 1-D "
        "rectangular potential barrier; compares to classical step-function result."
    ),
    equation=(
        r"T = \left[1 + \frac{V_0^2\sinh^2(\kappa a)}{4E(V_0-E)}\right]^{-1}, "
        r"\quad \kappa = \frac{\sqrt{2m(V_0-E)}}{\hbar}"
    ),
    category="simulations/quantum",
    parameters={
        "V0_eV": {
            "type": "float", "description": "Barrier height", "default": 5.0,
            "min": 0.01, "unit": "eV",
        },
        "barrier_width_nm": {
            "type": "float", "description": "Barrier width", "default": 0.5,
            "min": 0.001, "unit": "nm",
        },
        "E_range_eV": {
            "type": "array", "description": "Energy array to evaluate T at",
            "default": None, "unit": "eV",
        },
        "mass_amu": {
            "type": "float", "description": "Particle mass", "default": 1.0,
            "min": 1e-4, "unit": "amu",
        },
    },
    returns=(
        "numerical_result: T_quantum array; "
        "arrays['E_eV','T_quantum','T_classical']; "
        "scalars['T_at_V0_over_2','E_at_T_half_eV']; plot_path"
    ),
    fn=solve_quantum_tunneling,
)

register(
    name="simulate_wavepacket",
    description=(
        "Simulate a Gaussian wavepacket evolving under various 1-D potentials using the "
        "split-operator (FFT) method; produces snapshots, norm history, and an animation."
    ),
    equation=(
        r"i\hbar\frac{\partial\psi}{\partial t} = "
        r"\left[-\frac{\hbar^2}{2m}\frac{\partial^2}{\partial x^2} + V(x)\right]\psi"
    ),
    category="simulations/quantum",
    parameters={
        "x_range_nm": {
            "type": "float", "description": "Total spatial domain size",
            "default": 20.0, "min": 1.0, "unit": "nm",
        },
        "k0_invnm": {
            "type": "float", "description": "Initial wavevector (central momentum)",
            "default": 5.0, "unit": "1/nm",
        },
        "sigma_nm": {
            "type": "float", "description": "Initial wavepacket width (sigma)",
            "default": 1.0, "min": 0.01, "unit": "nm",
        },
        "V_type": {
            "type": "str", "description": "Potential type: 'free','barrier','harmonic','step'",
            "default": "free",
        },
        "V_params": {
            "type": "object", "description": "Parameters for the chosen potential",
            "default": None,
        },
        "t_max_fs": {
            "type": "float", "description": "Total simulation time", "default": 50.0,
            "min": 0.1, "unit": "fs",
        },
        "n_x": {
            "type": "int", "description": "Number of spatial grid points",
            "default": 500, "min": 64,
        },
        "n_t": {
            "type": "int", "description": "Number of time steps",
            "default": 500, "min": 20,
        },
        "mass_amu": {
            "type": "float", "description": "Particle mass", "default": 1.0,
            "min": 1e-4, "unit": "amu",
        },
    },
    returns=(
        "arrays['x_nm','t_fs_snapshots','norm_history','prob_density_0..19','V_eV']; "
        "scalars['group_velocity_m_s','transmission_coefficient']; "
        "plot_path (3-panel); animation_path (GIF)"
    ),
    fn=simulate_wavepacket,
)
