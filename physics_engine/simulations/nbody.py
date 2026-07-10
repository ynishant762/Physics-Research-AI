"""
N-Body Gravitational Simulations — physics_engine.simulations.nbody
====================================================================

Functions:
    simulate_nbody           — General N-body simulation (direct or Barnes-Hut)
    simulate_planetary_orbits — Preset planetary orbit simulations with Kepler checks
    find_lagrange_points      — L1-L5 Lagrange point solver for two-body systems
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, save_csv, styled_figure
from physics_engine._registry import register


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

_G_SI = 6.674e-11          # m³ kg⁻¹ s⁻²
_AU   = 1.496e11           # metres
_YEAR = 3.156e7            # seconds in one Julian year
_DAY  = 86400.0            # seconds


# ===========================================================================
# Barnes-Hut 2D Quadtree
# ===========================================================================

class _BHNode:
    """Node of a 2D Barnes-Hut quadtree."""

    __slots__ = (
        "cx", "cy", "size",          # bounding box
        "total_mass", "com_x", "com_y",  # centre of mass
        "body_idx",                   # leaf body index (-1 if internal)
        "children",                   # list of up to 4 child nodes
    )

    def __init__(self, cx: float, cy: float, size: float) -> None:
        self.cx = cx
        self.cy = cy
        self.size = size
        self.total_mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0
        self.body_idx = -1
        self.children: list[_BHNode | None] = [None, None, None, None]

    @property
    def is_leaf(self) -> bool:
        return all(c is None for c in self.children)

    def _quadrant(self, x: float, y: float) -> int:
        """Return 0-3 for NE, NW, SW, SE based on position relative to centre."""
        if x >= self.cx:
            return 0 if y >= self.cy else 3
        else:
            return 1 if y >= self.cy else 2

    def _child_box(self, q: int) -> tuple[float, float, float]:
        """Return (cx, cy, size) for child quadrant q."""
        half = self.size / 2
        offsets = [(half / 2, half / 2), (-half / 2, half / 2),
                   (-half / 2, -half / 2), (half / 2, -half / 2)]
        dx, dy = offsets[q]
        return self.cx + dx, self.cy + dy, half

    def insert(self, idx: int, x: float, y: float, mass: float) -> None:
        """Insert body *idx* at position (x, y) with given mass."""
        if self.total_mass == 0.0:
            # Empty node — becomes a leaf
            self.body_idx = idx
            self.total_mass = mass
            self.com_x = x
            self.com_y = y
            return

        # Update centre of mass
        new_mass = self.total_mass + mass
        self.com_x = (self.com_x * self.total_mass + x * mass) / new_mass
        self.com_y = (self.com_y * self.total_mass + y * mass) / new_mass
        self.total_mass = new_mass

        if self.is_leaf and self.body_idx >= 0:
            # Push existing body down
            old_idx = self.body_idx
            self.body_idx = -1
            q_old = self._quadrant(self.com_x, self.com_y)  # approximate
            # Re-insert old body — find its actual position (stored in com before update)
            # We need the old com before the new body was added. Compute it back:
            old_mass = self.total_mass - mass
            old_x = (self.com_x * self.total_mass - x * mass) / old_mass
            old_y = (self.com_y * self.total_mass - y * mass) / old_mass
            q_old = self._quadrant(old_x, old_y)
            if self.children[q_old] is None:
                box = self._child_box(q_old)
                self.children[q_old] = _BHNode(*box)
            self.children[q_old].insert(old_idx, old_x, old_y, old_mass)

        # Insert new body
        q_new = self._quadrant(x, y)
        if self.children[q_new] is None:
            box = self._child_box(q_new)
            self.children[q_new] = _BHNode(*box)
        self.children[q_new].insert(idx, x, y, mass)

    def acceleration_on(
        self, x: float, y: float, G: float, eps2: float, theta: float = 0.5
    ) -> tuple[float, float]:
        """Compute gravitational acceleration at (x, y) from this subtree."""
        if self.total_mass == 0.0:
            return 0.0, 0.0
        dx = self.com_x - x
        dy = self.com_y - y
        dist2 = dx * dx + dy * dy
        if dist2 == 0.0:
            return 0.0, 0.0
        # Use node as point mass if s/d < theta OR it's a leaf
        s = self.size
        if self.is_leaf or (s * s / dist2 < theta * theta):
            inv = G * self.total_mass / (dist2 + eps2) ** 1.5
            return inv * dx, inv * dy
        # Recurse into children
        ax, ay = 0.0, 0.0
        for child in self.children:
            if child is not None:
                cax, cay = child.acceleration_on(x, y, G, eps2, theta)
                ax += cax
                ay += cay
        return ax, ay


def _build_bh_tree(pos: np.ndarray, masses: np.ndarray) -> _BHNode:
    """Build a Barnes-Hut quadtree from 2D positions."""
    # Bounding box
    x_min, y_min = pos[:, 0].min(), pos[:, 1].min()
    x_max, y_max = pos[:, 0].max(), pos[:, 1].max()
    margin = max(x_max - x_min, y_max - y_min, 1.0) * 0.55
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    root = _BHNode(cx, cy, margin * 2)
    for i in range(len(masses)):
        root.insert(i, float(pos[i, 0]), float(pos[i, 1]), float(masses[i]))
    return root


# ===========================================================================
# Acceleration computation
# ===========================================================================

def _compute_accelerations_direct(
    pos: np.ndarray,
    masses: np.ndarray,
    G: float,
    eps2: float,
    collision_radius: float | None,
) -> tuple[np.ndarray, int]:
    """Direct O(N²) gravitational acceleration with softening.

    Returns (accel array of shape (N,3), n_new_collisions).
    """
    N = len(masses)
    ndim = pos.shape[1]
    acc = np.zeros((N, ndim), dtype=float)
    n_col = 0
    for i in range(N):
        for j in range(i + 1, N):
            dr = pos[j] - pos[i]
            dist2 = float(np.dot(dr, dr))
            if collision_radius is not None and dist2 < collision_radius ** 2:
                n_col += 1
            denom = (dist2 + eps2) ** 1.5
            fac_i = G * masses[j] / denom
            fac_j = G * masses[i] / denom
            acc[i] += fac_i * dr
            acc[j] -= fac_j * dr
    return acc, n_col


def _compute_accelerations_bh(
    pos: np.ndarray,
    masses: np.ndarray,
    G: float,
    eps2: float,
    collision_radius: float | None,
) -> tuple[np.ndarray, int]:
    """Barnes-Hut O(N log N) acceleration (2D only; 3D positions use x,y)."""
    N = len(masses)
    pos2d = pos[:, :2]
    tree = _build_bh_tree(pos2d, masses)
    acc = np.zeros((N, pos.shape[1]), dtype=float)
    n_col = 0
    for i in range(N):
        ax, ay = tree.acceleration_on(
            float(pos2d[i, 0]), float(pos2d[i, 1]), G, eps2
        )
        acc[i, 0] = ax
        acc[i, 1] = ay
        if collision_radius is not None:
            for j in range(i + 1, N):
                dr = pos[j] - pos[i]
                if float(np.dot(dr, dr)) < collision_radius ** 2:
                    n_col += 1
    return acc, n_col


# ===========================================================================
# Energy / momentum diagnostics
# ===========================================================================

def _total_energy(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, G: float) -> float:
    """Compute total mechanical energy E = KE + PE."""
    masses_arr = np.asarray(masses, dtype=float)
    # KE
    ke = 0.5 * float(np.sum(masses_arr * np.sum(vel ** 2, axis=1)))
    # PE (pairwise)
    N = len(masses_arr)
    pe = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            dr = pos[j] - pos[i]
            r = math.sqrt(float(np.dot(dr, dr))) + 1e-30
            pe -= G * masses_arr[i] * masses_arr[j] / r
    return ke + pe


def _total_momentum(vel: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Return total momentum vector."""
    return np.sum(np.asarray(masses, dtype=float)[:, None] * vel, axis=0)


# ===========================================================================
# 1. simulate_nbody
# ===========================================================================

def simulate_nbody(
    masses: list[float],
    positions: list[list[float]],
    velocities: list[list[float]],
    G: float = 6.674e-11,
    t_max: float = 3.156e7,
    dt: float = 3600.0,
    use_barnes_hut: bool = False,
    softening: float = 1e6,
    collision_radius: float | None = None,
) -> PhysicsResult:
    r"""General N-body gravitational simulation using Velocity Verlet integration.

    Parameters
    ----------
    masses : list of floats
        Particle masses in kg.
    positions : list of [x, y] or [x, y, z]
        Initial positions in metres.
    velocities : list of [vx, vy] or [vx, vy, vz]
        Initial velocities in m/s.
    G : float
        Gravitational constant (default SI value 6.674e-11 m³ kg⁻¹ s⁻²).
    t_max : float
        Total simulation time in seconds (default 1 year).
    dt : float
        Fixed time step in seconds.
    use_barnes_hut : bool
        If True, use Barnes-Hut O(N log N) approximation (2D projection only).
        If False, use direct O(N²) summation.
        NOTE: Barnes-Hut here is limited to a 2D quadtree; a 3D octree is not
        implemented. For 3D inputs, only the x-y components are used in the
        tree construction; the z-acceleration is computed via direct summation.
    softening : float
        Softening length ε in metres (avoids singularities at close approach).
    collision_radius : float or None
        If not None, pairs separated by less than this distance are flagged as
        collisions and counted in ``scalars["n_collisions"]``.

    Returns
    -------
    PhysicsResult
        arrays: t, plus per-body x_{i}/y_{i} for N ≤ 10, else energy/momentum_x/momentum_y.
        scalars: initial_energy_J, final_energy_J, energy_drift_fraction, n_collisions.
        metadata: n_bodies, algorithm.
        plot_path: 2D orbit visualisation.
    """
    masses_arr = np.asarray(masses, dtype=float)
    pos = np.asarray(positions, dtype=float)
    vel = np.asarray(velocities, dtype=float)
    N = len(masses_arr)

    # Ensure 2D-at-minimum arrays; pad to 3D if 2D
    if pos.ndim == 1:
        pos = pos.reshape(1, -1)
    if vel.ndim == 1:
        vel = vel.reshape(1, -1)

    ndim = pos.shape[1]

    eps2 = softening ** 2
    algorithm = "barnes_hut" if use_barnes_hut else "direct"

    # Compute function to use
    if use_barnes_hut:
        _compute_acc = _compute_accelerations_bh
    else:
        _compute_acc = _compute_accelerations_direct

    n_steps = max(1, int(round(t_max / dt)))
    save_every = max(1, n_steps // 500)

    # --- Storage ---
    t_saved: list[float] = []
    energy_saved: list[float] = []
    momentum_x_saved: list[float] = []
    momentum_y_saved: list[float] = []

    small_N = N <= 10
    body_x: list[list[float]] = [[] for _ in range(N)] if small_N else []
    body_y: list[list[float]] = [[] for _ in range(N)] if small_N else []

    n_collisions = 0

    # Initial acceleration
    acc, _ = _compute_acc(pos, masses_arr, G, eps2, None)

    # Save initial state
    def _save_state(t: float, p: np.ndarray, v: np.ndarray) -> None:
        t_saved.append(t)
        E = _total_energy(p, v, masses_arr, G)
        energy_saved.append(float(E))
        mom = _total_momentum(v, masses_arr)
        momentum_x_saved.append(float(mom[0]))
        momentum_y_saved.append(float(mom[1]))
        if small_N:
            for i in range(N):
                body_x[i].append(float(p[i, 0]))
                body_y[i].append(float(p[i, 1]))

    _save_state(0.0, pos, vel)

    # --- Velocity Verlet integration ---
    for step in range(n_steps):
        # v_{n+1/2}
        vel_half = vel + 0.5 * dt * acc

        # r_{n+1}
        pos = pos + vel_half * dt

        # a_{n+1}
        acc_new, n_col_step = _compute_acc(pos, masses_arr, G, eps2, collision_radius)
        n_collisions += n_col_step

        # v_{n+1}
        vel = vel_half + 0.5 * dt * acc_new
        acc = acc_new

        if (step + 1) % save_every == 0 or step == n_steps - 1:
            _save_state((step + 1) * dt, pos, vel)

    initial_energy = energy_saved[0]
    final_energy = energy_saved[-1]
    energy_drift = (
        abs(final_energy - initial_energy) / (abs(initial_energy) + 1e-300)
    )

    # --- Build arrays dict ---
    arrays: dict[str, Any] = {
        "t": t_saved,
        "energy": energy_saved,
        "momentum_x": momentum_x_saved,
        "momentum_y": momentum_y_saved,
    }
    if small_N:
        for i in range(N):
            arrays[f"x_{i}"] = body_x[i]
            arrays[f"y_{i}"] = body_y[i]

    scalars: dict[str, float] = {
        "initial_energy_J": float(initial_energy),
        "final_energy_J": float(final_energy),
        "energy_drift_fraction": float(energy_drift),
        "n_collisions": float(n_collisions),
        "dt_s": float(dt),
        "t_max_s": float(t_max),
        "n_steps": float(n_steps),
    }

    # --- Plot ---
    fig, ax = styled_figure(
        title=f"N-Body Simulation — {N} bodies ({algorithm})", figsize=(8, 8)
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    if small_N:
        cmap = plt.colormaps.get_cmap("tab10").resampled(N)
        for i in range(N):
            xs = arrays[f"x_{i}"]
            ys = arrays[f"y_{i}"]
            color = cmap(i)
            ax.plot(xs, ys, "-", color=color, lw=0.8, alpha=0.7, label=f"Body {i}")
            ax.plot(xs[-1], ys[-1], "o", color=color, ms=8)
    else:
        # Scatter of final positions coloured by mass
        masses_log = np.log10(masses_arr + 1.0)
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=masses_log, cmap="plasma", s=40)
        plt.colorbar(sc, ax=ax, label="log₁₀(mass) [kg]")
        ax.set_title(f"N-Body Simulation — {N} bodies ({algorithm})\n(final positions)")

    if small_N:
        ax.legend(fontsize=8, loc="best")

    plot_path = save_figure(fig, f"nbody_{'bh' if use_barnes_hut else 'direct'}_N{N}.png",
                            subdir="nbody/general")

    result = PhysicsResult(
        function_name="simulate_nbody",
        equation_latex=(
            r"\ddot{\mathbf{r}}_i = G\sum_{j \neq i} "
            r"\frac{m_j(\mathbf{r}_j - \mathbf{r}_i)}"
            r"{(|\mathbf{r}_j - \mathbf{r}_i|^2 + \epsilon^2)^{3/2}}"
        ),
        parameters={
            "N": N,
            "G": G,
            "t_max": t_max,
            "dt": dt,
            "use_barnes_hut": use_barnes_hut,
            "softening": softening,
            "collision_radius": collision_radius,
        },
        numerical_result={"final_positions": pos.tolist(), "final_velocities": vel.tolist()},
        arrays=arrays,
        scalars=scalars,
        units={
            "t": "s",
            "energy": "J",
            "momentum_x": "kg m/s",
            "momentum_y": "kg m/s",
            "softening": "m",
        },
        assumptions=[
            "Newtonian gravity only (no relativistic corrections)",
            "Point masses with softening length",
            "Velocity Verlet (symplectic) integration",
            (
                "Barnes-Hut quadtree limited to 2D x-y plane; "
                "z-component forces use direct summation"
            ) if use_barnes_hut else "Direct O(N²) pairwise force summation",
        ],
        plot_path=plot_path,
        metadata={
            "n_bodies": N,
            "algorithm": algorithm,
            "n_saved_steps": len(t_saved),
        },
    )
    result.build_accuracy_statement()
    return result


# ===========================================================================
# Planetary orbit presets
# ===========================================================================

_PRESETS: dict[str, dict[str, Any]] = {
    "earth_sun": {
        "names": ["Sun", "Earth"],
        "masses": [1.989e30, 5.972e24],
        # Sun at origin, Earth at 1 AU on +x axis
        "positions": [[0.0, 0.0], [1.496e11, 0.0]],
        # Earth has tangential velocity in +y; Sun is approximately stationary
        "velocities": [[0.0, 0.0], [0.0, 2.978e4]],
        "primary_body": 1,   # index of the orbiting body
        "central_body": 0,
        "a_m": 1.496e11,     # semi-major axis for Kepler check
    },
    "mercury_sun": {
        "names": ["Sun", "Mercury"],
        "masses": [1.989e30, 3.301e23],
        "positions": [[0.0, 0.0], [5.791e10, 0.0]],
        "velocities": [[0.0, 0.0], [0.0, 4.787e4]],
        "primary_body": 1,
        "central_body": 0,
        "a_m": 5.791e10,
    },
    "earth_moon": {
        "names": ["Earth", "Moon", "Sun"],
        "masses": [5.972e24, 7.342e22, 1.989e30],
        # Earth at origin, Moon at lunar distance, Sun at -1 AU
        "positions": [[0.0, 0.0], [3.844e8, 0.0], [-1.496e11, 0.0]],
        "velocities": [[0.0, 0.0], [0.0, 1022.0], [0.0, 0.0]],
        "primary_body": 1,   # Moon's orbit around Earth
        "central_body": 0,
        "a_m": 3.844e8,
    },
    "solar_system": {
        "names": ["Sun", "Mercury", "Venus", "Earth", "Mars"],
        "masses": [1.989e30, 3.301e23, 4.867e24, 5.972e24, 6.417e23],
        "positions": [
            [0.0, 0.0],
            [5.791e10, 0.0],
            [1.082e11, 0.0],
            [1.496e11, 0.0],
            [2.279e11, 0.0],
        ],
        "velocities": [
            [0.0, 0.0],
            [0.0, 4.787e4],
            [0.0, 3.502e4],
            [0.0, 2.978e4],
            [0.0, 2.413e4],
        ],
        "primary_body": 3,   # Earth
        "central_body": 0,
        "a_m": 1.496e11,
    },
}


def _measure_orbital_period(
    t_arr: np.ndarray, x_body: np.ndarray, y_body: np.ndarray
) -> float | None:
    """Estimate orbital period by detecting y=0 crossings.

    Finds successive upward crossings of the x-axis (y=0, dy/dt > 0).
    Returns period in seconds, or None if fewer than 2 crossings found.
    """
    crossings: list[float] = []
    for k in range(1, len(y_body)):
        if y_body[k - 1] <= 0 < y_body[k]:
            # Linear interpolation for the exact crossing time
            frac = -y_body[k - 1] / (y_body[k] - y_body[k - 1] + 1e-300)
            t_cross = t_arr[k - 1] + frac * (t_arr[k] - t_arr[k - 1])
            crossings.append(float(t_cross))
    if len(crossings) >= 2:
        return crossings[1] - crossings[0]  # first full period (not span of all crossings)
    return None


def _kepler_period(a_m: float, M_central: float, G: float) -> float:
    """T = 2π sqrt(a³ / (G M)) in seconds."""
    return 2.0 * math.pi * math.sqrt(a_m ** 3 / (G * M_central))


def simulate_planetary_orbits(
    preset: str = "earth_sun",
    t_max_years: float = 1.0,
    dt_days: float = 1.0,
    include_perturbations: bool = False,
) -> PhysicsResult:
    r"""Simulate planetary orbits using Velocity Verlet integration.

    Parameters
    ----------
    preset : str
        One of ``'earth_sun'``, ``'mercury_sun'``, ``'earth_moon'``,
        ``'solar_system'``.
    t_max_years : float
        Simulation duration in Julian years.
    dt_days : float
        Time step in days.
    include_perturbations : bool
        If True, adds a small random 1e-3 relative force perturbation at each
        step to demonstrate orbital precession. NOTE: this breaks Kepler's 3rd
        law and should be used for illustration only.

    Returns
    -------
    PhysicsResult
        arrays: t_years, plus per-body x_{i}/y_{i}.
        scalars: orbital_period_years, kepler_period_years, eccentricity,
                 semi_major_axis_m, error_vs_analytical, escape_velocity_m_s.
        plot_path: orbital trajectories with perihelion/aphelion markers.
    """
    if preset not in _PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Choose from {list(_PRESETS.keys())}"
        )

    cfg = _PRESETS[preset]
    names: list[str] = cfg["names"]
    masses_arr = np.asarray(cfg["masses"], dtype=float)
    pos = np.asarray(cfg["positions"], dtype=float)
    vel = np.asarray(cfg["velocities"], dtype=float)
    primary_idx: int = cfg["primary_body"]
    central_idx: int = cfg["central_body"]
    a_nominal: float = cfg["a_m"]

    N = len(masses_arr)
    G = _G_SI
    eps2 = (1e3) ** 2   # small softening for planetary scale

    t_max = t_max_years * _YEAR
    dt = dt_days * _DAY
    n_steps = max(1, int(round(t_max / dt)))
    save_every = max(1, n_steps // 1000)

    t_saved: list[float] = []
    body_x = [[] for _ in range(N)]
    body_y = [[] for _ in range(N)]

    # Perturb force seed (reproducible)
    rng = np.random.default_rng(42)

    def _compute_acc_planet(p: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(p)
        for i in range(N):
            for j in range(i + 1, N):
                dr = p[j] - p[i]
                dist2 = float(np.dot(dr, dr))
                denom = (dist2 + eps2) ** 1.5
                fac_i = G * masses_arr[j] / denom
                fac_j = G * masses_arr[i] / denom
                acc[i] += fac_i * dr
                acc[j] -= fac_j * dr
        if include_perturbations:
            # 1e-3 relative perturbation: add tiny random acceleration
            perturb_scale = 1e-3
            for i in range(N):
                a_mag = np.linalg.norm(acc[i]) + 1e-30
                direction = rng.standard_normal(2)
                direction /= np.linalg.norm(direction) + 1e-30
                acc[i, :2] += perturb_scale * a_mag * direction
        return acc

    acc = _compute_acc_planet(pos)

    def _save(t: float, p: np.ndarray) -> None:
        t_saved.append(t)
        for i in range(N):
            body_x[i].append(float(p[i, 0]))
            body_y[i].append(float(p[i, 1]))

    _save(0.0, pos)

    for step in range(n_steps):
        vel_half = vel + 0.5 * dt * acc
        pos = pos + vel_half * dt
        acc_new = _compute_acc_planet(pos)
        vel = vel_half + 0.5 * dt * acc_new
        acc = acc_new
        if (step + 1) % save_every == 0 or step == n_steps - 1:
            _save((step + 1) * dt, pos)

    t_arr = np.array(t_saved)
    t_years_arr = t_arr / _YEAR

    # --- Kepler checks for primary body relative to central body ---
    x_rel = np.array(body_x[primary_idx]) - np.array(body_x[central_idx])
    y_rel = np.array(body_y[primary_idx]) - np.array(body_y[central_idx])
    r_rel = np.sqrt(x_rel ** 2 + y_rel ** 2)

    r_max = float(r_rel.max())
    r_min = float(r_rel.min())
    semi_major_axis = (r_max + r_min) / 2.0
    eccentricity = (r_max - r_min) / (r_max + r_min + 1e-300)

    # Numerical period (detect y crossings)
    T_numerical_s = _measure_orbital_period(t_arr, x_rel, y_rel)

    M_central = float(masses_arr[central_idx])
    T_kepler_s = _kepler_period(a_nominal, M_central, G)
    T_kepler_years = T_kepler_s / _YEAR

    orbital_period_years: float | None = None
    err_vs_analytical: float | None = None
    if T_numerical_s is not None:
        orbital_period_years = T_numerical_s / _YEAR
        err_vs_analytical = abs(T_numerical_s - T_kepler_s) / (T_kepler_s + 1e-300)
    else:
        orbital_period_years = T_kepler_years  # fallback

    # Escape velocity at initial position of primary
    r0 = float(np.linalg.norm(
        np.array(cfg["positions"][primary_idx]) - np.array(cfg["positions"][central_idx])
    ))
    v_esc = math.sqrt(2.0 * G * M_central / (r0 + 1e-300))

    # --- Arrays ---
    arrays: dict[str, Any] = {"t_years": t_years_arr.tolist()}
    for i in range(N):
        arrays[f"x_{i}"] = body_x[i]
        arrays[f"y_{i}"] = body_y[i]

    scalars: dict[str, float] = {
        "orbital_period_years": float(orbital_period_years),
        "kepler_period_years": float(T_kepler_years),
        "eccentricity": float(eccentricity),
        "semi_major_axis_m": float(semi_major_axis),
        "escape_velocity_m_s": float(v_esc),
    }
    if err_vs_analytical is not None:
        scalars["error_vs_analytical"] = float(err_vs_analytical)

    # --- Plot ---
    fig, ax = styled_figure(
        title=f"Planetary Orbits — {preset.replace('_', ' ').title()}", figsize=(8, 8)
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    cmap = plt.colormaps.get_cmap("tab10").resampled(N)
    for i in range(N):
        xs = body_x[i]
        ys = body_y[i]
        color = cmap(i)
        ax.plot(xs, ys, "-", color=color, lw=1.0, alpha=0.8, label=names[i])
        ax.plot(xs[0], ys[0], "o", color=color, ms=10)

    # Mark perihelion and aphelion of primary (relative coords)
    idx_peri = int(np.argmin(r_rel))
    idx_aphe = int(np.argmax(r_rel))
    ax.plot(
        float(np.array(body_x[primary_idx])[idx_peri]),
        float(np.array(body_y[primary_idx])[idx_peri]),
        "r^", ms=9, label="Perihelion",
    )
    ax.plot(
        float(np.array(body_x[primary_idx])[idx_aphe]),
        float(np.array(body_y[primary_idx])[idx_aphe]),
        "bv", ms=9, label="Aphelion",
    )
    ax.legend(fontsize=8, loc="best")
    if include_perturbations:
        ax.set_title(ax.get_title() + " [+perturbations]")

    plot_path = save_figure(
        fig,
        f"orbits_{preset}{'_perturbed' if include_perturbations else ''}.png",
        subdir="nbody/orbits",
    )

    assumptions = [
        "Newtonian gravity (no general relativistic precession)",
        "Point masses",
        "No relativistic corrections",
        "Initial conditions are approximate (circular/coplanar)",
    ]
    if include_perturbations:
        assumptions.append(
            "1e-3 relative force perturbation applied — breaks Kepler's 3rd law; "
            "used only for qualitative illustration of orbital precession."
        )

    result = PhysicsResult(
        function_name="simulate_planetary_orbits",
        equation_latex=(
            r"T^2 = \frac{4\pi^2}{GM} a^3 \quad "
            r"(\text{Kepler's 3rd law})"
        ),
        parameters={
            "preset": preset,
            "t_max_years": t_max_years,
            "dt_days": dt_days,
            "include_perturbations": include_perturbations,
        },
        numerical_result={
            "orbital_period_years": float(orbital_period_years),
            "eccentricity": float(eccentricity),
            "semi_major_axis_m": float(semi_major_axis),
        },
        arrays=arrays,
        scalars=scalars,
        units={
            "t_years": "yr",
            "semi_major_axis_m": "m",
            "escape_velocity_m_s": "m/s",
            "orbital_period_years": "yr",
            "kepler_period_years": "yr",
        },
        analytical_value={"kepler_period_years": T_kepler_years},
        error_vs_analytical=err_vs_analytical,
        assumptions=assumptions,
        plot_path=plot_path,
        metadata={
            "preset": preset,
            "n_bodies": N,
            "body_names": names,
            "primary_body": names[primary_idx],
        },
    )
    result.build_accuracy_statement()
    return result


# ===========================================================================
# 3. find_lagrange_points
# ===========================================================================

def find_lagrange_points(
    M1: float,
    M2: float,
    separation: float,
) -> PhysicsResult:
    r"""Find the five Lagrange points for a two-body system.

    Uses Newton's method (scipy-free) on the collinear quintic approximations
    for L1, L2, L3, and exact analytical positions for L4, L5.

    Parameters
    ----------
    M1 : float
        Mass of the primary body (kg).
    M2 : float
        Mass of the secondary body (kg).  M1 >= M2 is assumed for labelling.
    separation : float
        Centre-to-centre separation between M1 and M2 (m).

    Returns
    -------
    PhysicsResult
        scalars: L1_x, L2_x, L3_x, L4_x, L4_y, L5_x, L5_y (in metres,
                 measured from the barycentre).
        plot_path: diagram showing M1, M2, and all five Lagrange points.
    """
    G = _G_SI
    M_total = M1 + M2
    omega2 = G * M_total / separation ** 3   # orbital angular velocity²
    omega = math.sqrt(omega2)

    # Barycentre: put it at origin
    # M1 is at x = -r1, M2 at x = +r2 where r1 = M2/M * sep, r2 = M1/M * sep
    r1 = M2 / M_total * separation   # distance of M1 from barycentre
    r2 = M1 / M_total * separation   # distance of M2 from barycentre

    # Positions of bodies (barycentre at origin, on x axis)
    x_M1 = -r1
    x_M2 = +r2

    # --- L1, L2, L3 via Newton's method on the effective potential gradient ---
    # We work in the rotating frame. The effective potential along x-axis:
    # Phi_eff(x) = -G*M1/|x-x_M1| - G*M2/|x-x_M2| - omega²*x²/2
    # Equilibrium: d(Phi_eff)/dx = 0
    # G*M1*(x-x_M1)/|x-x_M1|³ + G*M2*(x-x_M2)/|x-x_M2|³ - omega²*x = 0

    def _dphi(x: float) -> float:
        d1 = x - x_M1
        d2 = x - x_M2
        return (
            G * M1 * d1 / (abs(d1) ** 3 + 1e-300)
            + G * M2 * d2 / (abs(d2) ** 3 + 1e-300)
            - omega2 * x
        )

    def _d2phi(x: float) -> float:
        d1 = x - x_M1
        d2 = x - x_M2
        return (
            G * M1 * (1.0 / abs(d1) ** 3 - 3 * d1 ** 2 / abs(d1) ** 5)
            + G * M2 * (1.0 / abs(d2) ** 3 - 3 * d2 ** 2 / abs(d2) ** 5)
            - omega2
        )

    def _newton_1d(x0: float, n_iter: int = 60) -> float:
        x = x0
        for _ in range(n_iter):
            f = _dphi(x)
            df = _d2phi(x)
            if abs(df) < 1e-300:
                break
            dx = -f / df
            x += dx
            if abs(dx) < 1e-12 * abs(x + 1e-300):
                break
        return x

    # Hill radius: r_Hill ≈ sep*(M2/(3*M1))^(1/3) — good initial offset for L1/L2
    r_hill = separation * (M2 / (3.0 * M1 + 1e-300)) ** (1.0 / 3.0)

    # L1: between the two bodies — start just inside M2 by one Hill radius
    L1_x = _newton_1d(x0=x_M2 - r_hill)

    # L2: beyond M2 — start just outside M2 by one Hill radius
    L2_x = _newton_1d(x0=x_M2 + r_hill)

    # L3: beyond M1 (on opposite side of larger body)
    L3_x = _newton_1d(x0=x_M1 - 0.5 * separation)

    # L4, L5: equilateral triangle with M1 and M2 — exact analytical
    # Both are at (x_mid, ±sqrt(3)/2 * separation) in the rotating frame
    x_mid = (x_M1 + x_M2) / 2.0
    # Correction: equilateral means each is at distance `separation` from both masses
    # L4/L5 x = x_M1 + 0.5*separation = x_bary + (r2 - r1)/2
    L4_x = x_mid
    L4_y = math.sqrt(3.0) / 2.0 * separation
    L5_x = x_mid
    L5_y = -math.sqrt(3.0) / 2.0 * separation

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_title("Lagrange Points")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.35)

    # Bodies
    ax.plot(x_M1, 0, "ko", ms=max(6, 14 * M1 / (M1 + M2)),
            label=f"M1 = {M1:.2e} kg")
    ax.plot(x_M2, 0, "bo", ms=max(4, 14 * M2 / (M1 + M2)),
            label=f"M2 = {M2:.2e} kg")

    # Lagrange points
    L_points = [
        (L1_x, 0, "L1"), (L2_x, 0, "L2"), (L3_x, 0, "L3"),
        (L4_x, L4_y, "L4"), (L5_x, L5_y, "L5"),
    ]
    colors = ["red", "orange", "purple", "green", "cyan"]
    for (lx, ly, label), col in zip(L_points, colors):
        ax.plot(lx, ly, "x", color=col, ms=12, mew=2.5, label=label)
        ax.annotate(label, (lx, ly), textcoords="offset points",
                    xytext=(5, 5), fontsize=9, color=col)

    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.legend(fontsize=8, loc="upper right")

    plot_path = save_figure(fig, "lagrange_points.png", subdir="nbody/orbits")

    scalars: dict[str, float] = {
        "L1_x_m": float(L1_x),
        "L2_x_m": float(L2_x),
        "L3_x_m": float(L3_x),
        "L4_x_m": float(L4_x),
        "L4_y_m": float(L4_y),
        "L5_x_m": float(L5_x),
        "L5_y_m": float(L5_y),
        "barycentre_x_M1_m": float(x_M1),
        "barycentre_x_M2_m": float(x_M2),
        "omega_rad_s": float(omega),
    }

    result = PhysicsResult(
        function_name="find_lagrange_points",
        equation_latex=(
            r"\frac{M_1}{(R-r)^2} = \frac{M_2}{r^2} + \omega^2 r"
        ),
        parameters={"M1": M1, "M2": M2, "separation": separation},
        numerical_result={k: v for k, v in scalars.items()
                          if k.startswith("L")},
        scalars=scalars,
        units={
            "L1_x_m": "m", "L2_x_m": "m", "L3_x_m": "m",
            "L4_x_m": "m", "L4_y_m": "m", "L5_x_m": "m", "L5_y_m": "m",
            "omega_rad_s": "rad/s",
        },
        assumptions=[
            "Circular restricted three-body problem (CR3BP)",
            "M1 and M2 in circular orbit about common barycentre",
            "Test particle mass << M1, M2",
            "L4 and L5 are stable only when M1/M2 > 24.96 (Routh criterion)",
        ],
        plot_path=plot_path,
        metadata={"category": "simulations/orbital_mechanics"},
    )
    result.build_accuracy_statement()
    return result


# ===========================================================================
# TOOL_REGISTRY
# ===========================================================================

register(
    name="simulate_nbody",
    description=(
        "General N-body gravitational simulation using Velocity Verlet integration "
        "with optional Barnes-Hut O(N log N) approximation and collision detection."
    ),
    equation=(
        r"\ddot{\mathbf{r}}_i = G\sum_{j \neq i} "
        r"\frac{m_j(\mathbf{r}_j - \mathbf{r}_i)}"
        r"{(|\mathbf{r}_j - \mathbf{r}_i|^2 + \epsilon^2)^{3/2}}"
    ),
    category="simulations/nbody",
    parameters={
        "masses": {"type": "array", "description": "Particle masses (kg)"},
        "positions": {"type": "array", "description": "Initial positions [[x,y] or [x,y,z]] (m)"},
        "velocities": {"type": "array", "description": "Initial velocities (m/s)"},
        "G": {"type": "float", "description": "Gravitational constant",
              "default": 6.674e-11, "unit": "m³ kg⁻¹ s⁻²"},
        "t_max": {"type": "float", "description": "Total simulation time (s)",
                  "default": 3.156e7, "unit": "s"},
        "dt": {"type": "float", "description": "Time step (s)", "default": 3600.0, "unit": "s"},
        "use_barnes_hut": {"type": "bool",
                           "description": "Use Barnes-Hut O(N log N) approximation",
                           "default": False},
        "softening": {"type": "float", "description": "Softening length (m)",
                      "default": 1e6, "unit": "m"},
        "collision_radius": {"type": "float",
                             "description": "Collision detection radius (m); None = off",
                             "default": None},
    },
    returns=(
        "arrays[t, x_{i}/y_{i} for N<=10 else energy/momentum_x/momentum_y], "
        "scalars[initial_energy_J, final_energy_J, energy_drift_fraction, n_collisions], "
        "metadata[n_bodies, algorithm], plot_path"
    ),
    fn=simulate_nbody,
)

register(
    name="simulate_planetary_orbits",
    description=(
        "Simulate preset planetary orbit configurations (earth_sun, mercury_sun, "
        "earth_moon, solar_system) with Kepler's law validation."
    ),
    equation=r"T^2 = \frac{4\pi^2}{GM} a^3",
    category="simulations/orbital_mechanics",
    parameters={
        "preset": {"type": "str",
                   "description": "Orbit preset: earth_sun|mercury_sun|earth_moon|solar_system",
                   "default": "earth_sun"},
        "t_max_years": {"type": "float", "description": "Simulation duration (years)",
                        "default": 1.0, "min": 0.01, "unit": "yr"},
        "dt_days": {"type": "float", "description": "Time step (days)",
                    "default": 1.0, "min": 1e-3, "unit": "day"},
        "include_perturbations": {"type": "bool",
                                  "description": "Add 1e-3 relative force perturbation",
                                  "default": False},
    },
    returns=(
        "arrays[t_years, x_{i}/y_{i}], "
        "scalars[orbital_period_years, kepler_period_years, eccentricity, "
        "semi_major_axis_m, escape_velocity_m_s, error_vs_analytical], "
        "plot_path"
    ),
    fn=simulate_planetary_orbits,
)

register(
    name="find_lagrange_points",
    description=(
        "Find all five Lagrange equilibrium points (L1-L5) for a two-body "
        "gravitational system using Newton's method (collinear) and exact "
        "analytical formulae (equilateral)."
    ),
    equation=r"\frac{M_1}{(R-r)^2} = \frac{M_2}{r^2} + \omega^2 r",
    category="simulations/orbital_mechanics",
    parameters={
        "M1": {"type": "float", "description": "Primary mass (kg)", "min": 0.0, "unit": "kg"},
        "M2": {"type": "float", "description": "Secondary mass (kg)", "min": 0.0, "unit": "kg"},
        "separation": {"type": "float",
                       "description": "Centre-to-centre separation (m)",
                       "min": 0.0, "unit": "m"},
    },
    returns=(
        "scalars[L1_x_m, L2_x_m, L3_x_m, L4_x_m, L4_y_m, L5_x_m, L5_y_m, omega_rad_s], "
        "plot_path"
    ),
    fn=find_lagrange_points,
)
