"""
Computational Physics — Monte Carlo Physics Methods
====================================================

Metropolis Monte Carlo for the 1D Ising chain and Monte Carlo integration
with importance sampling.

Public API
----------
    metropolis_ising_1d   — Metropolis MC for 1D Ising model
    monte_carlo_integral  — MC integration for multi-dimensional integrands
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import gamma as _gamma

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# 1. Metropolis Ising 1D
# ---------------------------------------------------------------------------

def metropolis_ising_1d(
    N: int = 100,
    J: float = 1.0,
    T: float = 2.0,
    n_steps: int = 100_000,
    seed: int = 42,
) -> PhysicsResult:
    """
    Metropolis Monte Carlo for the 1D Ising chain.

    Hamiltonian:  H = -J Σ σᵢ σᵢ₊₁   (periodic BC)

    Exact results (1D):
    - Free energy:      F = -N kB T ln(2 cosh(J/T))
    - Mean energy:      <E>/N = -J tanh(J/T)
    - Magnetisation:    <M> = 0 for T > 0 (no phase transition in 1D)

    Parameters
    ----------
    N       : chain length
    J       : coupling constant
    T       : temperature (kB = 1)
    n_steps : number of Metropolis sweeps (each sweep = N flip attempts)
    seed    : RNG seed
    """
    rng = np.random.default_rng(seed)
    beta = 1.0 / T

    # Initialise random spin configuration
    spins = rng.choice([-1, 1], size=N).astype(np.float64)

    def _energy(s: np.ndarray) -> float:
        return float(-J * np.sum(s * np.roll(s, -1)))

    E = _energy(spins)

    # Recording stride: record every (n_steps * N // 1000) flip attempts
    total_flips = n_steps * N
    record_every = max(1, total_flips // 1000)

    t_list = []
    e_list = []
    m2_list = []

    flip_count = 0
    for sweep in range(n_steps):
        for _ in range(N):
            i = rng.integers(0, N)
            # Energy change for flipping spin i
            left = spins[(i - 1) % N]
            right = spins[(i + 1) % N]
            dE = 2.0 * J * spins[i] * (left + right)

            if dE < 0.0 or rng.random() < math.exp(-beta * dE):
                spins[i] = -spins[i]
                E += dE

            flip_count += 1
            if flip_count % record_every == 0:
                M = float(np.sum(spins))
                t_list.append(flip_count)
                e_list.append(E / N)
                m2_list.append((M / N) ** 2)

    t_arr = np.array(t_list, dtype=float)
    e_arr = np.array(e_list)
    m2_arr = np.array(m2_list)

    # Discard first 20% as equilibration
    n_eq = len(e_arr) // 5
    e_eq = e_arr[n_eq:]
    m2_eq = m2_arr[n_eq:]

    mean_E = float(np.mean(e_eq))
    mean_M2 = float(np.mean(m2_eq))

    # Exact values (kB = 1)
    exact_E_per_spin = float(-J * math.tanh(J / T))
    exact_free_energy = float(-N * T * math.log(2.0 * math.cosh(J / T)))

    # Relative error on energy
    denom = abs(exact_E_per_spin) if abs(exact_E_per_spin) > 1e-12 else 1.0
    error_vs_analytical = abs(mean_E - exact_E_per_spin) / denom

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(t_arr, e_arr, alpha=0.7, color='steelblue', linewidth=0.5)
    ax1.axhline(exact_E_per_spin, color='red', linestyle='--', label=f"Exact: {exact_E_per_spin:.4f}")
    ax1.axhline(mean_E, color='green', linestyle=':', label=f"MC mean: {mean_E:.4f}")
    ax1.set_xlabel("MC flip index")
    ax1.set_ylabel("E/N")
    ax1.set_title(f"1D Ising energy/spin (N={N}, T={T}, J={J})")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.35)

    ax2.plot(t_arr, m2_arr, alpha=0.7, color='darkorange', linewidth=0.5)
    ax2.set_xlabel("MC flip index")
    ax2.set_ylabel("<M²>/N²")
    ax2.set_title("Magnetisation squared")
    ax2.grid(True, alpha=0.35)

    plt.tight_layout()
    plot_path = save_figure(fig, f"ising1d_N{N}_T{T}.png",
                            subdir="computational_physics/mc/ising1d")

    result = PhysicsResult(
        function_name="metropolis_ising_1d",
        equation_latex=r"H = -J \sum_i \sigma_i \sigma_{i+1}",
        parameters=dict(N=N, J=J, T=T, n_steps=n_steps, seed=seed),
        numerical_result={"mean_E_per_spin": mean_E, "mean_M2": mean_M2},
        arrays={
            "t": t_arr.tolist(),
            "energy_per_spin": e_arr.tolist(),
            "magnetisation_squared": m2_arr.tolist(),
        },
        scalars={
            "mean_E_per_spin": mean_E,
            "mean_M2": mean_M2,
            "exact_E_per_spin": exact_E_per_spin,
            "exact_free_energy": exact_free_energy,
        },
        analytical_value=exact_E_per_spin,
        error_vs_analytical=error_vs_analytical,
        plot_path=plot_path,
        assumptions=[
            "Periodic boundary conditions",
            "Metropolis algorithm (single spin flips)",
            "kB = 1 (natural units)",
            "1D chain — no phase transition at any finite T",
        ],
        metadata={"model": "1D Ising", "N": N, "J": J, "T": T},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 2. Monte Carlo Integration
# ---------------------------------------------------------------------------

def _integrand_and_exact(integrand: str, n_dim: int):
    """
    Return (f_fn, exact_value, domain_bounds) for the chosen integrand.

    f_fn(x) : x has shape (n_samples, n_dim)
    """
    if integrand == 'gaussian':
        bounds = [(-4.0, 4.0)] * n_dim
        norm = (2.0 * math.pi) ** (-n_dim / 2.0)

        def f_fn(x):
            return norm * np.exp(-0.5 * np.sum(x ** 2, axis=1))

        # Exact: (erf(4/√2))^d  * (2π)^(d/2) * norm * (8)^d ... simplified:
        # integral of gaussian over [-4,4]^d = (erf(4/√2))^d
        erf_val = math.erf(4.0 / math.sqrt(2.0))
        exact = float(erf_val ** n_dim)
        return f_fn, exact, bounds

    elif integrand == 'oscillatory':
        bounds = [(0.0, 1.0)] * 1  # always 1D for oscillatory

        def f_fn(x):
            return np.cos(2.0 * math.pi * x[:, 0])

        exact = 0.0
        return f_fn, exact, bounds

    elif integrand == 'heaviside':
        # d-dimensional unit sphere volume
        bounds = [(-1.0, 1.0)] * n_dim

        def f_fn(x):
            return (np.sum(x ** 2, axis=1) < 1.0).astype(float)

        exact = math.pi ** (n_dim / 2.0) / math.gamma(n_dim / 2.0 + 1.0)
        return f_fn, exact, bounds

    else:
        raise ValueError(f"Unknown integrand '{integrand}'.")


def monte_carlo_integral(
    integrand: str = 'gaussian',
    n_dim: int = 1,
    n_samples: int = 100_000,
    seed: int = 42,
) -> PhysicsResult:
    """
    Monte Carlo integration using uniform sampling.

    Integrands
    ----------
    'gaussian'    : Normalised d-dim Gaussian, integrate over [-4,4]^d
    'oscillatory' : cos(2πx), d=1, [0,1], exact=0
    'heaviside'   : unit sphere indicator, exact = π^(d/2)/Γ(d/2+1)

    Parameters
    ----------
    integrand : 'gaussian' | 'oscillatory' | 'heaviside'
    n_dim     : number of dimensions (1, 2, or 3)
    n_samples : number of MC samples
    seed      : RNG seed
    """
    rng = np.random.default_rng(seed)

    # For oscillatory, force n_dim=1
    if integrand == 'oscillatory':
        n_dim = 1

    f_fn, exact, bounds = _integrand_and_exact(integrand, n_dim)
    bounds_arr = np.array(bounds)  # (n_dim, 2)
    lows = bounds_arr[:, 0]
    highs = bounds_arr[:, 1]
    volume = float(np.prod(highs - lows))

    # Sample uniformly from the domain
    x = rng.uniform(lows, highs, size=(n_samples, len(bounds)))
    f_vals = f_fn(x)

    # Running mean (chunked for convergence plot)
    n_chunks = min(200, n_samples)
    chunk_size = n_samples // n_chunks
    running_est = []
    for k in range(1, n_chunks + 1):
        running_est.append(volume * float(np.mean(f_vals[: k * chunk_size])))

    mc_value = volume * float(np.mean(f_vals))
    mc_std = volume * float(np.std(f_vals) / np.sqrt(n_samples))

    # Error vs analytical
    denom = abs(exact) if abs(exact) > 1e-12 else 1.0
    error_vs_analytical = abs(mc_value - exact) / denom

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    x_chunks = np.arange(1, n_chunks + 1) * chunk_size
    ax1.plot(x_chunks, running_est, color='steelblue', linewidth=1.0)
    ax1.axhline(exact, color='red', linestyle='--', label=f"Exact: {exact:.6f}")
    ax1.set_xlabel("Samples")
    ax1.set_ylabel("Integral estimate")
    ax1.set_title(f"MC convergence — {integrand} ({n_dim}D)")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.35)

    # Histogram of function values
    ax2.hist(f_vals, bins=50, color='steelblue', edgecolor='k', linewidth=0.3, density=True)
    ax2.set_xlabel("f(x)")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Integrand distribution (n={n_samples})")
    ax2.grid(True, alpha=0.35)

    plt.tight_layout()
    plot_path = save_figure(fig, f"mc_integral_{integrand}_{n_dim}d.png",
                            subdir="computational_physics/mc/integral")

    result = PhysicsResult(
        function_name="monte_carlo_integral",
        equation_latex=r"I = \int_\Omega f(\mathbf{x})\,d\mathbf{x} \approx \frac{|\Omega|}{N}\sum_{i=1}^N f(\mathbf{x}_i)",
        parameters=dict(integrand=integrand, n_dim=n_dim, n_samples=n_samples, seed=seed),
        numerical_result=mc_value,
        arrays={
            "running_estimate": running_est,
            "sample_count": x_chunks.tolist(),
        },
        scalars={
            "mc_value": mc_value,
            "mc_std": mc_std,
            "exact_value": float(exact),
            "volume": volume,
        },
        analytical_value=exact,
        error_vs_analytical=error_vs_analytical,
        plot_path=plot_path,
        assumptions=[
            "Uniform sampling (crude MC, not importance sampling)",
            f"Domain: {bounds}",
            f"{n_samples} samples",
            "Standard error decreases as 1/√N",
        ],
        metadata={"integrand": integrand, "n_dim": n_dim, "n_samples": n_samples},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

register(
    name="metropolis_ising_1d",
    description="Metropolis Monte Carlo for the 1D Ising chain with exact comparison.",
    equation=r"H = -J \sum_i \sigma_i \sigma_{i+1}",
    category="computational_physics/mc",
    parameters={
        "N": {"type": "int", "description": "Chain length", "default": 100, "min": 4},
        "J": {"type": "float", "description": "Coupling constant", "default": 1.0},
        "T": {"type": "float", "description": "Temperature (kB=1)", "default": 2.0, "min": 0.01},
        "n_steps": {"type": "int", "description": "MC sweeps", "default": 100000, "min": 100},
        "seed": {"type": "int", "description": "RNG seed", "default": 42},
    },
    returns="PhysicsResult with t, energy_per_spin, magnetisation_squared arrays; exact and MC energy scalars",
    fn=metropolis_ising_1d,
)

register(
    name="monte_carlo_integral",
    description="Monte Carlo integration for multi-dimensional integrands.",
    equation=r"I \approx \frac{|\Omega|}{N}\sum_{i=1}^N f(\mathbf{x}_i)",
    category="computational_physics/mc",
    parameters={
        "integrand": {"type": "str", "description": "gaussian | oscillatory | heaviside", "default": "gaussian"},
        "n_dim": {"type": "int", "description": "Number of dimensions (1-3)", "default": 1, "min": 1, "max": 3},
        "n_samples": {"type": "int", "description": "Number of MC samples", "default": 100000, "min": 100},
        "seed": {"type": "int", "description": "RNG seed", "default": 42},
    },
    returns="PhysicsResult with running_estimate array; mc_value, exact_value, error_vs_analytical scalars",
    fn=monte_carlo_integral,
)
