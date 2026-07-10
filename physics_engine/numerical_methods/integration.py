"""
Numerical Integration — physics_engine.numerical_methods.integration
====================================================================

Core integration methods (return PhysicsResult, no plots):
    trapezoidal_rule, simpsons_rule, gaussian_quadrature, monte_carlo_integration

Physics application wrappers (return PhysicsResult with analytical comparison + plots):
    integrate_gaussian_probability, compute_partition_function, estimate_pi_monte_carlo
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf
from numpy.polynomial.legendre import leggauss

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, styled_figure
from physics_engine._registry import register


# ---------------------------------------------------------------------------
# 1. Trapezoidal Rule
# ---------------------------------------------------------------------------

def trapezoidal_rule(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int = 1000,
) -> PhysicsResult:
    r"""Composite trapezoidal rule.

    I ≈ (h/2)[f(a) + 2*sum_{i=1}^{n-1} f(x_i) + f(b)]
    where h = (b-a)/n.

    Richardson extrapolation error: |I(n) - I(n//2)| / 3
    """
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    fv = np.array([f(xi) for xi in x])

    # Composite trapezoidal with n intervals
    I_n = h * (0.5 * fv[0] + np.sum(fv[1:-1]) + 0.5 * fv[-1])

    # Richardson extrapolation: compute with n//2 intervals
    n2 = max(1, n // 2)
    h2 = (b - a) / n2
    x2 = np.linspace(a, b, n2 + 1)
    fv2 = np.array([f(xi) for xi in x2])
    I_n2 = h2 * (0.5 * fv2[0] + np.sum(fv2[1:-1]) + 0.5 * fv2[-1])
    error_est = abs(I_n - I_n2) / 3.0

    result = PhysicsResult(
        function_name="trapezoidal_rule",
        equation_latex=(
            r"\int_a^b f(x)\,dx \approx "
            r"\frac{h}{2}\left[f(a)+2\sum_{i=1}^{n-1}f(x_i)+f(b)\right]"
        ),
        parameters={"a": a, "b": b, "n": n},
        numerical_result=float(I_n),
        arrays={
            "x": x.tolist(),
            "f_values": fv.tolist(),
        },
        scalars={"h": h, "n_intervals": float(n)},
        units={},
        error_estimate=float(error_est),
        metadata={"method": "Composite Trapezoidal", "order": 2},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 2. Simpson's Rule
# ---------------------------------------------------------------------------

def simpsons_rule(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int = 1000,
) -> PhysicsResult:
    r"""Composite Simpson's 1/3 rule.

    n must be even. Uses:
    I ≈ (h/3)[f(x_0) + 4f(x_1) + 2f(x_2) + ... + 4f(x_{n-1}) + f(x_n)]

    Richardson extrapolation error: |I(n) - I(n//2)| / 15
    """
    if n % 2 != 0:
        raise ValueError(
            f"Simpson's rule requires an even number of intervals, got n={n}."
        )

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    fv = np.array([f(xi) for xi in x])

    # Build Simpson weights: 1, 4, 2, 4, 2, ..., 4, 1
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4.0   # odd indices
    weights[2:-2:2] = 2.0   # even interior indices
    I_n = (h / 3.0) * np.dot(weights, fv)

    # Richardson extrapolation with n//2
    n2 = max(2, (n // 2) if (n // 2) % 2 == 0 else (n // 2) + 1)
    h2 = (b - a) / n2
    x2 = np.linspace(a, b, n2 + 1)
    fv2 = np.array([f(xi) for xi in x2])
    weights2 = np.ones(n2 + 1)
    weights2[1:-1:2] = 4.0
    weights2[2:-2:2] = 2.0
    I_n2 = (h2 / 3.0) * np.dot(weights2, fv2)
    error_est = abs(I_n - I_n2) / 15.0

    result = PhysicsResult(
        function_name="simpsons_rule",
        equation_latex=(
            r"\int_a^b f(x)\,dx \approx "
            r"\frac{h}{3}\left[f(x_0)+4f(x_1)+2f(x_2)+\cdots+f(x_n)\right]"
        ),
        parameters={"a": a, "b": b, "n": n},
        numerical_result=float(I_n),
        arrays={
            "x": x.tolist(),
            "f_values": fv.tolist(),
        },
        scalars={"h": h, "n_intervals": float(n)},
        units={},
        error_estimate=float(error_est),
        metadata={"method": "Composite Simpson's 1/3", "order": 4},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 3. Gaussian Quadrature
# ---------------------------------------------------------------------------

def gaussian_quadrature(
    f: Callable[[float], float],
    a: float,
    b: float,
    n_points: int = 10,
) -> PhysicsResult:
    r"""Gauss-Legendre quadrature on [a, b].

    Maps [-1, 1] -> [a, b]: x = (b-a)/2 * t + (a+b)/2
    I ≈ sum_{i=1}^n w_i * f(x_i)   (on [-1,1])
      = (b-a)/2 * sum_{i=1}^n w_i * f(x_mapped_i)

    Error estimate: |result - simpsons_rule(f, a, b, n=10000).numerical_result|
    """
    # Gauss-Legendre nodes and weights on [-1,1]
    nodes_ref, weights_ref = leggauss(n_points)

    # Map to [a, b]
    nodes_mapped = 0.5 * (b - a) * nodes_ref + 0.5 * (a + b)
    weights_scaled = 0.5 * (b - a) * weights_ref

    f_vals = np.array([f(xi) for xi in nodes_mapped])
    I = float(np.dot(weights_scaled, f_vals))

    # Error estimate: difference from high-accuracy Simpson reference
    ref = simpsons_rule(f, a, b, n=10000)
    error_est = abs(I - float(ref.numerical_result))

    result = PhysicsResult(
        function_name="gaussian_quadrature",
        equation_latex=r"\int_{-1}^{1} f(x)\,dx \approx \sum_{i=1}^n w_i f(x_i)",
        parameters={"a": a, "b": b, "n_points": n_points},
        numerical_result=I,
        arrays={
            "nodes": nodes_mapped.tolist(),
            "weights": weights_scaled.tolist(),
        },
        scalars={"n_function_evaluations": float(n_points)},
        units={},
        error_estimate=float(error_est),
        metadata={"method": "Gauss-Legendre", "order": 2 * n_points - 1},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 4. Monte Carlo Integration
# ---------------------------------------------------------------------------

def monte_carlo_integration(
    f: Callable[[float], float],
    a: float,
    b: float,
    n_samples: int = 100_000,
    seed: int = 42,
) -> PhysicsResult:
    r"""Monte Carlo integration via uniform sampling.

    I ≈ (b - a) * mean(f(x_i)),  x_i ~ Uniform(a, b)
    1σ error: (b - a) * std(f_samples) / sqrt(n)

    cumulative_estimate stored every 1000 samples.
    """
    rng = np.random.default_rng(seed)
    x_samples = rng.uniform(a, b, n_samples)
    f_samples = np.array([f(xi) for xi in x_samples])

    mean_f = float(np.mean(f_samples))
    std_f = float(np.std(f_samples, ddof=1))
    integral = (b - a) * mean_f
    error_est = (b - a) * std_f / math.sqrt(n_samples)

    # Cumulative estimate every 1000 samples
    step = 1000
    checkpoints = list(range(step, n_samples + 1, step))
    if not checkpoints or checkpoints[-1] != n_samples:
        checkpoints.append(n_samples)
    cumulative = []
    for cp in checkpoints:
        cumulative.append(float((b - a) * np.mean(f_samples[:cp])))

    result = PhysicsResult(
        function_name="monte_carlo_integration",
        equation_latex=(
            r"\int_a^b f(x)\,dx \approx (b-a)\langle f \rangle \pm "
            r"(b-a)\frac{\sigma_f}{\sqrt{n}}"
        ),
        parameters={"a": a, "b": b, "n_samples": n_samples, "seed": seed},
        numerical_result=float(integral),
        arrays={
            "cumulative_estimate": cumulative,
        },
        scalars={
            "n_samples": float(n_samples),
            "std_f": std_f,
        },
        units={},
        error_estimate=float(error_est),
        metadata={"method": "Monte Carlo uniform sampling", "seed": seed},
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 5. integrate_gaussian_probability
# ---------------------------------------------------------------------------

def integrate_gaussian_probability(
    mu: float = 0.0,
    sigma: float = 1.0,
    a: float = -1.0,
    b: float = 1.0,
    method: str = "gaussian_quadrature",
    n: int = 100,
) -> PhysicsResult:
    r"""Compute P(a <= X <= b) for X ~ N(mu, sigma^2).

    f(x) = (1 / (sigma * sqrt(2*pi))) * exp(-(x-mu)^2 / (2*sigma^2))
    Analytical: 0.5 * (erf((b-mu)/(sigma*sqrt(2))) - erf((a-mu)/(sigma*sqrt(2))))
    """
    sqrt2 = math.sqrt(2.0)
    sqrt2pi = math.sqrt(2.0 * math.pi)

    def gaussian_pdf(x: float) -> float:
        return math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * sqrt2pi)

    # Numerical integration
    method_lower = method.lower()
    if method_lower == "gaussian_quadrature":
        raw = gaussian_quadrature(gaussian_pdf, a, b, n_points=n)
    elif method_lower == "simpsons_rule" or method_lower == "simpsons":
        _n = n if n % 2 == 0 else n + 1
        raw = simpsons_rule(gaussian_pdf, a, b, n=_n)
    elif method_lower == "trapezoidal_rule" or method_lower == "trapezoidal":
        raw = trapezoidal_rule(gaussian_pdf, a, b, n=n)
    elif method_lower == "monte_carlo":
        raw = monte_carlo_integration(gaussian_pdf, a, b, n_samples=n)
    else:
        raw = gaussian_quadrature(gaussian_pdf, a, b, n_points=n)

    numerical = float(raw.numerical_result)

    # Analytical solution via erf
    exact = 0.5 * (erf((b - mu) / (sigma * sqrt2)) - erf((a - mu) / (sigma * sqrt2)))
    exact = float(exact)

    error_rel = abs(numerical - exact) / (abs(exact) + 1e-300)

    # --- Plot: Gaussian PDF with shaded region ---
    x_plot = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 800)
    y_plot = np.array([gaussian_pdf(xi) for xi in x_plot])

    fig, ax = styled_figure(
        title=f"Gaussian PDF: mu={mu}, sigma={sigma}  P({a} <= X <= {b})"
    )
    ax.plot(x_plot, y_plot, "b-", lw=2, label=rf"$N(\mu={mu}, \sigma^2={sigma**2})$")

    # Shade region [a, b]
    mask = (x_plot >= a) & (x_plot <= b)
    ax.fill_between(x_plot[mask], y_plot[mask], alpha=0.35, color="blue",
                    label=rf"$P={numerical:.6f}$")
    ax.axvline(a, color="gray", ls="--", lw=1, alpha=0.7)
    ax.axvline(b, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    plot_path = save_figure(fig, "gaussian_probability.png", subdir="integration")

    result = PhysicsResult(
        function_name="integrate_gaussian_probability",
        equation_latex=(
            r"P(a \le X \le b) = "
            r"\frac{1}{\sigma\sqrt{2\pi}}\int_a^b e^{-(x-\mu)^2/(2\sigma^2)}\,dx"
        ),
        parameters={
            "mu": mu, "sigma": sigma, "a": a, "b": b,
            "method": method, "n": n,
        },
        numerical_result=numerical,
        arrays={},
        scalars={
            "exact": exact,
            "numerical": numerical,
        },
        units={},
        error_estimate=raw.error_estimate,
        analytical_value=exact,
        error_vs_analytical=error_rel,
        assumptions=[
            "Normal distribution",
            "Exact erf-based analytical solution used for comparison",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 6. compute_partition_function
# ---------------------------------------------------------------------------

def compute_partition_function(
    energy_levels_eV: list | np.ndarray,
    temperature_K: float = 300.0,
    method: str = "trapezoidal",
    n: int = 1000,
) -> PhysicsResult:
    r"""Compute the canonical partition function Z = sum_n exp(-E_n / k_B T).

    Energies are given in eV. k_B = 8.617333e-5 eV/K.

    Also computes:
      <E> = (1/Z) sum_n E_n exp(-E_n / k_BT)
      F   = -k_BT ln(Z)
      S   = (<E> - F) / T
    """
    kB = 8.617333e-5  # eV/K
    kBT = kB * temperature_K
    energy_levels = np.asarray(energy_levels_eV, dtype=float)

    boltzmann_weights = np.exp(-energy_levels / kBT)
    Z = float(np.sum(boltzmann_weights))
    mean_energy = float(np.sum(energy_levels * boltzmann_weights) / Z)
    free_energy = float(-kBT * math.log(Z))
    entropy = float((mean_energy - free_energy) / temperature_K)

    # --- Plot: Boltzmann weights bar chart ---
    n_levels = len(energy_levels)
    level_indices = np.arange(n_levels)

    fig, ax = styled_figure(
        title=rf"Boltzmann Weights at T={temperature_K:.0f} K"
    )
    ax.bar(level_indices, boltzmann_weights, color="steelblue", alpha=0.8,
           edgecolor="navy")
    ax.set_xlabel("Energy Level Index n")
    ax.set_ylabel(r"$e^{-E_n/k_BT}$")
    ax.set_xticks(level_indices)
    ax.set_xticklabels([f"{e:.3g}" for e in energy_levels], rotation=45, ha="right",
                       fontsize=8)
    ax.set_xlabel("Energy (eV)")
    plot_path = save_figure(fig, "partition_function.png", subdir="integration")

    result = PhysicsResult(
        function_name="compute_partition_function",
        equation_latex=r"Z = \sum_n e^{-E_n / k_B T}",
        parameters={
            "energy_levels_eV": energy_levels.tolist(),
            "temperature_K": temperature_K,
            "method": method,
            "n": n,
        },
        numerical_result=Z,
        arrays={},
        scalars={
            "mean_energy_eV": mean_energy,
            "free_energy_eV": free_energy,
            "entropy_eV_per_K": entropy,
            "kBT_eV": kBT,
            "n_levels": float(n_levels),
        },
        units={
            "energy_levels_eV": "eV",
            "temperature_K": "K",
            "mean_energy_eV": "eV",
            "free_energy_eV": "eV",
            "entropy_eV_per_K": "eV/K",
        },
        assumptions=[
            "Non-degenerate energy levels",
            "Canonical ensemble",
            "Boltzmann statistics",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# 7. estimate_pi_monte_carlo
# ---------------------------------------------------------------------------

def estimate_pi_monte_carlo(
    n_samples: int = 1_000_000,
    seed: int = 42,
) -> PhysicsResult:
    r"""Estimate pi via circle-in-square Monte Carlo.

    Points (x, y) ~ Uniform(-1, 1)^2. Inside circle if x^2 + y^2 <= 1.
    pi ≈ 4 * (n_inside / n_total)

    Error estimate: 4 * sqrt(p * (1-p) / n_samples)  where p = n_inside/n_total
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n_samples)
    y = rng.uniform(-1.0, 1.0, n_samples)
    inside = (x ** 2 + y ** 2) <= 1.0
    n_inside = int(np.sum(inside))
    p = n_inside / n_samples
    pi_est = 4.0 * p
    error_est = 4.0 * math.sqrt(p * (1.0 - p) / n_samples)
    error_vs_analytical = abs(pi_est - math.pi) / math.pi

    # Convergence history at log-spaced checkpoints
    log_steps = [10 ** i for i in range(3, int(math.log10(n_samples)) + 1)]
    if not log_steps or log_steps[-1] != n_samples:
        log_steps.append(n_samples)
    # Keep only valid checkpoints
    log_steps = [s for s in log_steps if s <= n_samples]

    dist2 = x ** 2 + y ** 2
    n_hist = []
    pi_hist = []
    for cp in log_steps:
        p_cp = float(np.sum(dist2[:cp] <= 1.0)) / cp
        n_hist.append(cp)
        pi_hist.append(4.0 * p_cp)

    # --- Plots: scatter + convergence subplot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(r"Monte Carlo Estimation of $\pi$")

    # Scatter (limit to 50000 for readability)
    n_plot = min(50_000, n_samples)
    inside_plot = inside[:n_plot]
    ax1.scatter(x[:n_plot][inside_plot], y[:n_plot][inside_plot],
                s=0.3, color="blue", alpha=0.4, label="Inside")
    ax1.scatter(x[:n_plot][~inside_plot], y[:n_plot][~inside_plot],
                s=0.3, color="red", alpha=0.4, label="Outside")
    theta_circle = np.linspace(0, 2 * math.pi, 300)
    ax1.plot(np.cos(theta_circle), np.sin(theta_circle), "k-", lw=1.5)
    ax1.set_aspect("equal")
    ax1.set_title(rf"Scatter (N={n_samples:,}), $\hat{{\pi}}={pi_est:.6f}$")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(markerscale=8, loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Convergence
    ax2.semilogx(n_hist, pi_hist, "b.-", lw=2, label=r"$\hat{\pi}$ estimate")
    ax2.axhline(math.pi, color="r", ls="--", lw=1.5, label=rf"$\pi={math.pi:.6f}$")
    ax2.set_xlabel("Number of samples")
    ax2.set_ylabel(r"$\hat{\pi}$")
    ax2.set_title(r"Convergence of $\hat{\pi}$")
    ax2.legend()
    ax2.grid(True, alpha=0.35)

    fig.tight_layout()
    plot_path = save_figure(fig, "pi_monte_carlo.png", subdir="integration")

    result = PhysicsResult(
        function_name="estimate_pi_monte_carlo",
        equation_latex=(
            r"\pi \approx 4 \cdot \frac{\text{points inside circle}}{N}"
        ),
        parameters={"n_samples": n_samples, "seed": seed},
        numerical_result=float(pi_est),
        arrays={
            "n_samples_history": n_hist,
            "pi_estimate_history": pi_hist,
        },
        scalars={
            "n_inside": float(n_inside),
            "p_inside": p,
        },
        units={},
        error_estimate=float(error_est),
        analytical_value=math.pi,
        error_vs_analytical=error_vs_analytical,
        assumptions=[
            "Uniform sampling in [-1,1]^2",
            "Circle of radius 1 centred at origin",
            "Convergence O(1/sqrt(N)) by CLT",
        ],
        plot_path=plot_path,
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# TOOL_REGISTRY — register all 7 functions
# ---------------------------------------------------------------------------

register(
    name="trapezoidal_rule",
    description=(
        "Composite trapezoidal rule for numerical integration of f on [a,b] "
        "with n uniform intervals; O(h^2) accurate, Richardson extrapolation error."
    ),
    equation=(
        r"\int_a^b f(x)\,dx \approx "
        r"\frac{h}{2}\left[f(a)+2\sum_{i=1}^{n-1}f(x_i)+f(b)\right]"
    ),
    category="numerical_methods/integration",
    parameters={
        "f": {"type": "callable", "description": "Integrand f(x) -> float"},
        "a": {"type": "float", "description": "Lower integration limit"},
        "b": {"type": "float", "description": "Upper integration limit"},
        "n": {"type": "int", "description": "Number of intervals", "default": 1000,
              "min": 1},
    },
    returns=(
        "numerical_result (float), error_estimate (Richardson), "
        "arrays['x','f_values'], scalars['h','n_intervals']"
    ),
    fn=trapezoidal_rule,
)

register(
    name="simpsons_rule",
    description=(
        "Composite Simpson's 1/3 rule for numerical integration of f on [a,b]; "
        "O(h^4) accurate, n must be even, Richardson extrapolation error."
    ),
    equation=(
        r"\int_a^b f(x)\,dx \approx "
        r"\frac{h}{3}\left[f(x_0)+4f(x_1)+2f(x_2)+\cdots+f(x_n)\right]"
    ),
    category="numerical_methods/integration",
    parameters={
        "f": {"type": "callable", "description": "Integrand f(x) -> float"},
        "a": {"type": "float", "description": "Lower integration limit"},
        "b": {"type": "float", "description": "Upper integration limit"},
        "n": {"type": "int", "description": "Number of intervals (must be even)",
              "default": 1000, "min": 2},
    },
    returns=(
        "numerical_result (float), error_estimate (Richardson), "
        "arrays['x','f_values'], scalars['h','n_intervals']"
    ),
    fn=simpsons_rule,
)

register(
    name="gaussian_quadrature",
    description=(
        "Gauss-Legendre quadrature on [a,b]; exact for polynomials up to degree 2n-1; "
        "error estimated against high-accuracy Simpson reference."
    ),
    equation=r"\int_{-1}^{1} f(x)\,dx \approx \sum_{i=1}^n w_i f(x_i)",
    category="numerical_methods/integration",
    parameters={
        "f": {"type": "callable", "description": "Integrand f(x) -> float"},
        "a": {"type": "float", "description": "Lower integration limit"},
        "b": {"type": "float", "description": "Upper integration limit"},
        "n_points": {"type": "int", "description": "Number of quadrature nodes",
                     "default": 10, "min": 1},
    },
    returns=(
        "numerical_result (float), error_estimate, "
        "arrays['nodes','weights'], scalars['n_function_evaluations']"
    ),
    fn=gaussian_quadrature,
)

register(
    name="monte_carlo_integration",
    description=(
        "Monte Carlo integration of f on [a,b] using n_samples uniform random points; "
        "1-sigma statistical error estimate."
    ),
    equation=(
        r"\int_a^b f(x)\,dx \approx (b-a)\langle f \rangle \pm "
        r"(b-a)\frac{\sigma_f}{\sqrt{n}}"
    ),
    category="numerical_methods/integration",
    parameters={
        "f": {"type": "callable", "description": "Integrand f(x) -> float"},
        "a": {"type": "float", "description": "Lower integration limit"},
        "b": {"type": "float", "description": "Upper integration limit"},
        "n_samples": {"type": "int", "description": "Number of random samples",
                      "default": 100000, "min": 10},
        "seed": {"type": "int", "description": "Random seed for reproducibility",
                 "default": 42},
    },
    returns=(
        "numerical_result (float), error_estimate (1-sigma), "
        "arrays['cumulative_estimate'], scalars['n_samples','std_f']"
    ),
    fn=monte_carlo_integration,
)

register(
    name="integrate_gaussian_probability",
    description=(
        "Compute P(a <= X <= b) for X ~ N(mu, sigma^2) numerically and compare to "
        "the exact erf-based analytical solution; produces a PDF shading plot."
    ),
    equation=(
        r"P(a \le X \le b) = "
        r"\frac{1}{\sigma\sqrt{2\pi}}\int_a^b e^{-(x-\mu)^2/(2\sigma^2)}\,dx"
    ),
    category="numerical_methods/integration",
    parameters={
        "mu": {"type": "float", "description": "Mean of normal distribution",
               "default": 0.0},
        "sigma": {"type": "float", "description": "Standard deviation", "default": 1.0,
                  "min": 1e-10},
        "a": {"type": "float", "description": "Lower integration limit", "default": -1.0},
        "b": {"type": "float", "description": "Upper integration limit", "default": 1.0},
        "method": {"type": "str",
                   "description": "Integration method name", "default": "gaussian_quadrature"},
        "n": {"type": "int", "description": "Points/intervals for the method",
              "default": 100, "min": 2},
    },
    returns=(
        "numerical_result (probability), error_vs_analytical, "
        "analytical_value, plot_path"
    ),
    fn=integrate_gaussian_probability,
)

register(
    name="compute_partition_function",
    description=(
        "Compute the canonical partition function Z = sum_n exp(-E_n/k_BT) for "
        "discrete energy levels; returns mean energy, free energy, entropy, and bar chart."
    ),
    equation=r"Z = \sum_n e^{-E_n / k_B T}",
    category="numerical_methods/integration",
    parameters={
        "energy_levels_eV": {"type": "array",
                             "description": "Energy levels in eV", "unit": "eV"},
        "temperature_K": {"type": "float", "description": "Temperature in Kelvin",
                          "default": 300.0, "min": 1e-3, "unit": "K"},
        "method": {"type": "str", "description": "Integration method (for metadata)",
                   "default": "trapezoidal"},
        "n": {"type": "int", "description": "Grid points if continuous approx used",
              "default": 1000, "min": 2},
    },
    returns=(
        "numerical_result (Z), scalars['mean_energy_eV','free_energy_eV',"
        "'entropy_eV_per_K'], plot_path"
    ),
    fn=compute_partition_function,
)

register(
    name="estimate_pi_monte_carlo",
    description=(
        "Estimate pi via circle-in-square Monte Carlo; convergence O(1/sqrt(N)); "
        "produces scatter plot and convergence curve."
    ),
    equation=r"\pi \approx 4 \cdot \frac{\text{points inside circle}}{N}",
    category="numerical_methods/integration",
    parameters={
        "n_samples": {"type": "int", "description": "Number of random points",
                      "default": 1000000, "min": 100},
        "seed": {"type": "int", "description": "Random seed", "default": 42},
    },
    returns=(
        "numerical_result (pi estimate), error_estimate, error_vs_analytical, "
        "arrays['n_samples_history','pi_estimate_history'], plot_path"
    ),
    fn=estimate_pi_monte_carlo,
)
