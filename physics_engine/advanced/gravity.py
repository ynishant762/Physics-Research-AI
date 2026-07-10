"""
Gravitational Orbit Simulator — physics_engine.advanced.gravity
===============================================================

RK4 with adaptive timestep (Richardson extrapolation) for high-accuracy
multi-body gravitational orbit integration.

Functions:
    simulate_gravitational_orbits — preset orbital configurations with adaptive RK4
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, styled_figure
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------
_G_SI  = 6.674e-11   # m³ kg⁻¹ s⁻²
_AU    = 1.496e11    # metres
_YEAR  = 3.156e7     # seconds in one Julian year
_DAY   = 86400.0     # seconds


# ---------------------------------------------------------------------------
# Preset configurations
# ---------------------------------------------------------------------------

_PRESETS: dict[str, dict[str, Any]] = {
    "earth_sun": {
        "names":     ["Sun", "Earth"],
        "masses":    [1.989e30, 5.972e24],
        "positions": [[0.0, 0.0], [_AU, 0.0]],
        "velocities": [[0.0, 0.0], [0.0, 2.978e4]],
        "dt_max_days": 1.0,
    },
    "solar_inner": {
        "names":     ["Sun", "Mercury", "Venus", "Earth", "Mars"],
        "masses":    [1.989e30, 3.301e23, 4.867e24, 5.972e24, 6.417e23],
        "positions": [
            [0.0,      0.0],
            [5.791e10, 0.0],
            [1.082e11, 0.0],
            [_AU,      0.0],
            [2.279e11, 0.0],
        ],
        "velocities": [
            [0.0,    0.0],
            [0.0,  4.787e4],
            [0.0,  3.502e4],
            [0.0,  2.978e4],
            [0.0,  2.413e4],
        ],
        "dt_max_days": 1.0,
    },
    "binary_star": {
        # Two equal-mass stars 1 AU apart in circular orbit
        # v_circ = sqrt(G*M / (2*R)) for each star around the COM
        # R = separation/2 = 0.5 AU; M_star = 1 M_sun
        # v = sqrt(G * M_total / (4 * R)) = sqrt(G * 2*M_star / (4 * R))
        "names":  ["Star A", "Star B"],
        "masses": [1.989e30, 1.989e30],
        "positions":  [[-0.5 * _AU, 0.0], [0.5 * _AU, 0.0]],
        # v_circ for circular orbit: each star at R=0.5AU around COM
        # |F| = G*M²/(2R)² per star; centripetal = M*v²/R
        # => v = sqrt(G*M / (4*R)) where R=0.5*AU
        "velocities": [[0.0, -math.sqrt(_G_SI * 1.989e30 / (4 * 0.5 * _AU))],
                       [0.0,  math.sqrt(_G_SI * 1.989e30 / (4 * 0.5 * _AU))]],
        # Orbital period ~ 2*pi*R/v ~ 1 year for this setup
        "dt_max_days": 1.0,
    },
    "three_body_lagrange": {
        # Sun + Jupiter + Trojan asteroid at L4
        # L4 forms an equilateral triangle; r_L4 = r_Jupiter = 5.2 AU
        # v_L4 same angular velocity as Jupiter
        "names":     ["Sun", "Jupiter", "Trojan"],
        "masses":    [1.989e30, 1.898e27, 1.0e15],  # asteroid mass negligible
        "positions": [
            [0.0,            0.0],
            [5.2 * _AU,      0.0],
            [5.2 * _AU * math.cos(math.pi / 3), 5.2 * _AU * math.sin(math.pi / 3)],
        ],
        # Jupiter orbital velocity
        # Trojan at L4 shares Jupiter's angular velocity
        "velocities": [
            [0.0, 0.0],
            [0.0, math.sqrt(_G_SI * 1.989e30 / (5.2 * _AU))],
            [
                -math.sqrt(_G_SI * 1.989e30 / (5.2 * _AU)) * math.sin(math.pi / 3),
                 math.sqrt(_G_SI * 1.989e30 / (5.2 * _AU)) * math.cos(math.pi / 3),
            ],
        ],
        "dt_max_days": 30.0,
    },
}


# ---------------------------------------------------------------------------
# RK4 integrator helpers
# ---------------------------------------------------------------------------

def _derivatives(state: np.ndarray, masses: np.ndarray, G: float) -> np.ndarray:
    """Compute time derivatives [v, a] for all bodies from flattened state vector."""
    N = len(masses)
    # state layout: [x0, y0, x1, y1, ..., vx0, vy0, vx1, vy1, ...]
    pos = state[:2 * N].reshape(N, 2)
    vel = state[2 * N:].reshape(N, 2)

    acc = np.zeros((N, 2), dtype=float)
    for i in range(N):
        for j in range(i + 1, N):
            dr = pos[j] - pos[i]
            dist2 = float(np.dot(dr, dr))
            dist3 = (dist2 ** 1.5) + 1e-300
            fac_i = G * masses[j] / dist3
            fac_j = G * masses[i] / dist3
            acc[i] += fac_i * dr
            acc[j] -= fac_j * dr

    dstate = np.empty_like(state)
    dstate[:2 * N] = vel.ravel()
    dstate[2 * N:] = acc.ravel()
    return dstate


def _rk4_step(state: np.ndarray, masses: np.ndarray, G: float, h: float) -> np.ndarray:
    """Single RK4 step of size h."""
    k1 = _derivatives(state,            masses, G)
    k2 = _derivatives(state + 0.5*h*k1, masses, G)
    k3 = _derivatives(state + 0.5*h*k2, masses, G)
    k4 = _derivatives(state + h*k3,     masses, G)
    return state + (h / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)


def _total_energy(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, G: float) -> float:
    """Total mechanical energy (KE + PE)."""
    ke = 0.5 * float(np.sum(masses * np.sum(vel ** 2, axis=1)))
    pe = 0.0
    N = len(masses)
    for i in range(N):
        for j in range(i + 1, N):
            dr = pos[j] - pos[i]
            r = math.sqrt(float(np.dot(dr, dr))) + 1e-300
            pe -= G * masses[i] * masses[j] / r
    return ke + pe


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_gravitational_orbits(
    preset: str = "earth_sun",
    t_max_years: float = 1.0,
    rtol: float = 1e-6,
    fixed_dt_days: float | None = None,
    output_every: int = 10,
) -> PhysicsResult:
    r"""Simulate gravitational orbits using RK4 with adaptive timestep.

    Parameters
    ----------
    preset : str
        One of ``'earth_sun'``, ``'solar_inner'``, ``'binary_star'``,
        ``'three_body_lagrange'``.
    t_max_years : float
        Simulation duration in Julian years.
    rtol : float
        Relative tolerance for adaptive timestep (Richardson extrapolation).
        Ignored when ``fixed_dt_days`` is set.
    fixed_dt_days : float or None
        If provided, use a fixed timestep (days) instead of adaptive control.
    output_every : int
        Save state every this many integration steps.

    Returns
    -------
    PhysicsResult
        arrays: t_years, x_{name}, y_{name} for each body.
        scalars: n_steps, final_energy_drift, min_dt_days, max_dt_days.
        plot_path: orbital trajectories with body labels.
    """
    if preset not in _PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Choose from {list(_PRESETS.keys())}"
        )

    cfg = _PRESETS[preset]
    names: list[str] = cfg["names"]
    masses = np.asarray(cfg["masses"], dtype=float)
    pos0   = np.asarray(cfg["positions"],  dtype=float)
    vel0   = np.asarray(cfg["velocities"], dtype=float)
    N = len(masses)
    G = _G_SI

    t_max   = t_max_years * _YEAR
    dt_max  = cfg["dt_max_days"] * _DAY

    # Initial state vector
    state = np.concatenate([pos0.ravel(), vel0.ravel()])

    # Initial energy
    E0 = _total_energy(pos0, vel0, masses, G)

    # Storage
    t_saved:  list[float]       = []
    body_x:   list[list[float]] = [[] for _ in range(N)]
    body_y:   list[list[float]] = [[] for _ in range(N)]

    def _save(t: float, s: np.ndarray) -> None:
        t_saved.append(t)
        pos = s[:2 * N].reshape(N, 2)
        for i in range(N):
            body_x[i].append(float(pos[i, 0]))
            body_y[i].append(float(pos[i, 1]))

    _save(0.0, state)

    t      = 0.0
    n_step = 0
    min_dt = dt_max
    max_dt = 0.0

    if fixed_dt_days is not None:
        # Fixed timestep mode
        h = fixed_dt_days * _DAY
        while t < t_max:
            h = min(h, t_max - t)
            state = _rk4_step(state, masses, G, h)
            t += h
            n_step += 1
            min_dt = min(min_dt, h)
            max_dt = max(max_dt, h)
            if n_step % output_every == 0 or t >= t_max:
                _save(t, state)
    else:
        # Adaptive timestep: Richardson extrapolation
        h = dt_max / 10.0  # conservative initial step

        while t < t_max:
            h = min(h, t_max - t)

            # Full step
            y1 = _rk4_step(state, masses, G, h)

            # Two half steps
            y_half = _rk4_step(state, masses, G, 0.5 * h)
            y2 = _rk4_step(y_half, masses, G, 0.5 * h)

            # Error estimate (Richardson: 4th-order method → error ~ h^5 / 15)
            err_vec = np.abs(y1 - y2)
            scale = np.abs(y2) + 1e-30
            err = float(np.max(err_vec / scale)) / 15.0

            if err > rtol and h > _DAY * 0.001:
                # Reject step, halve h
                h *= 0.5
                continue

            # Accept step using the more accurate y2
            state = y2
            t += h
            n_step += 1
            min_dt = min(min_dt, h)
            max_dt = max(max_dt, h)

            if n_step % output_every == 0 or t >= t_max:
                _save(t, state)

            # Adjust stepsize for next step
            if err < rtol / 10.0 and h < dt_max:
                h = min(h * 2.0, dt_max)

    # Final energy
    pos_f = state[:2 * N].reshape(N, 2)
    vel_f = state[2 * N:].reshape(N, 2)
    E_f   = _total_energy(pos_f, vel_f, masses, G)
    energy_drift = abs(E_f - E0) / (abs(E0) + 1e-300)

    t_years_list = [t / _YEAR for t in t_saved]

    # Build arrays dict
    arrays: dict[str, Any] = {"t_years": t_years_list}
    for i, name in enumerate(names):
        key = name.lower().replace(" ", "_")
        arrays[f"x_{key}"] = body_x[i]
        arrays[f"y_{key}"] = body_y[i]

    scalars: dict[str, float] = {
        "n_steps":           float(n_step),
        "final_energy_drift": float(energy_drift),
        "min_dt_days":       float(min_dt / _DAY),
        "max_dt_days":       float(max_dt / _DAY),
    }

    # --- Plot ---
    fig, ax = styled_figure(
        title=f"Gravitational Orbits — {preset.replace('_', ' ').title()}",
        figsize=(8, 8),
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")

    cmap = plt.colormaps.get_cmap("tab10").resampled(N)
    for i, name in enumerate(names):
        key = name.lower().replace(" ", "_")
        xs = np.array(arrays[f"x_{key}"]) / _AU
        ys = np.array(arrays[f"y_{key}"]) / _AU
        color = cmap(i)
        ax.plot(xs, ys, "-", color=color, lw=1.0, alpha=0.8, label=name)
        ax.plot(xs[-1], ys[-1], "o", color=color, ms=8)
        ax.annotate(name, (float(xs[-1]), float(ys[-1])),
                    textcoords="offset points", xytext=(5, 5), fontsize=8, color=color)

    ax.legend(fontsize=8, loc="best")
    plot_path = save_figure(
        fig,
        f"gravity_{preset}.png",
        subdir="advanced/gravity",
    )

    result = PhysicsResult(
        function_name="simulate_gravitational_orbits",
        equation_latex=(
            r"\ddot{\mathbf{r}}_i = G\sum_{j \neq i} "
            r"\frac{m_j(\mathbf{r}_j - \mathbf{r}_i)}{|\mathbf{r}_j - \mathbf{r}_i|^3}"
        ),
        parameters={
            "preset":        preset,
            "t_max_years":   t_max_years,
            "rtol":          rtol,
            "fixed_dt_days": fixed_dt_days,
            "output_every":  output_every,
        },
        numerical_result={
            "energy_drift": float(energy_drift),
            "n_steps":      n_step,
        },
        arrays=arrays,
        scalars=scalars,
        units={
            "t_years":       "yr",
            "x_{name}":      "m",
            "y_{name}":      "m",
            "min_dt_days":   "day",
            "max_dt_days":   "day",
        },
        assumptions=[
            "Newtonian gravity",
            "Point masses",
            "No GR corrections",
        ],
        plot_path=plot_path,
        metadata={
            "preset":     preset,
            "body_names": names,
            "category":   "advanced/gravity",
        },
    )
    result.build_accuracy_statement()
    return result


# ---------------------------------------------------------------------------
# TOOL_REGISTRY
# ---------------------------------------------------------------------------

register(
    name="simulate_gravitational_orbits",
    description=(
        "Gravitational orbit simulator using RK4 with adaptive timestep "
        "(Richardson extrapolation). Supports Earth-Sun, inner solar system, "
        "binary star, and Sun-Jupiter Trojan (L4) presets."
    ),
    equation=(
        r"\ddot{\mathbf{r}}_i = G\sum_{j \neq i} "
        r"\frac{m_j(\mathbf{r}_j - \mathbf{r}_i)}{|\mathbf{r}_j - \mathbf{r}_i|^3}"
    ),
    category="advanced/gravity",
    parameters={
        "preset": {
            "type": "str",
            "description": "Orbit preset: earth_sun|solar_inner|binary_star|three_body_lagrange",
            "default": "earth_sun",
        },
        "t_max_years": {
            "type": "float", "description": "Simulation duration (years)",
            "default": 1.0, "min": 0.01, "unit": "yr",
        },
        "rtol": {
            "type": "float", "description": "Adaptive timestep relative tolerance",
            "default": 1e-6,
        },
        "fixed_dt_days": {
            "type": "float", "description": "Fixed timestep in days (None = adaptive)",
            "default": None, "unit": "day",
        },
        "output_every": {
            "type": "int", "description": "Save every Nth step",
            "default": 10, "min": 1,
        },
    },
    returns=(
        "arrays[t_years, x_{name}, y_{name}]; "
        "scalars[n_steps, final_energy_drift, min_dt_days, max_dt_days]; "
        "plot_path"
    ),
    fn=simulate_gravitational_orbits,
)
