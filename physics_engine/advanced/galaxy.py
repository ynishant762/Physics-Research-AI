"""
Galaxy Formation Toy Model — physics_engine.advanced.galaxy
============================================================

2D N-body galaxy simulation with Barnes-Hut tree and leapfrog integration.
Supports disk galaxy, galaxy collision, and spiral initialisation.

Functions:
    simulate_galaxy — N-body galaxy model (vectorised + Barnes-Hut)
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
# Galaxy units: G=1, mass=10^10 M_sun, length=1 kpc, time=1 Gyr
# ---------------------------------------------------------------------------

_G_GAL   = 1.0    # galaxy units
_SOFT    = 0.1    # softening length (kpc)
_SOFT2   = _SOFT ** 2


# ---------------------------------------------------------------------------
# Barnes-Hut 2D quadtree (galaxy units)
# ---------------------------------------------------------------------------

class _BHNode:
    """Node of a 2D Barnes-Hut quadtree (galaxy units)."""

    __slots__ = (
        "cx", "cy", "size",
        "total_mass", "com_x", "com_y",
        "body_idx", "children",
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
        if x >= self.cx:
            return 0 if y >= self.cy else 3
        else:
            return 1 if y >= self.cy else 2

    def _child_box(self, q: int) -> tuple[float, float, float]:
        half = self.size / 2.0
        offsets = [
            ( half / 2,  half / 2),
            (-half / 2,  half / 2),
            (-half / 2, -half / 2),
            ( half / 2, -half / 2),
        ]
        dx, dy = offsets[q]
        return self.cx + dx, self.cy + dy, half

    def insert(self, idx: int, x: float, y: float, mass: float) -> None:
        if self.total_mass == 0.0:
            self.body_idx = idx
            self.total_mass = mass
            self.com_x = x
            self.com_y = y
            return

        new_mass = self.total_mass + mass
        self.com_x = (self.com_x * self.total_mass + x * mass) / new_mass
        self.com_y = (self.com_y * self.total_mass + y * mass) / new_mass
        self.total_mass = new_mass

        if self.is_leaf and self.body_idx >= 0:
            old_idx = self.body_idx
            self.body_idx = -1
            old_mass = self.total_mass - mass
            old_x = (self.com_x * self.total_mass - x * mass) / old_mass
            old_y = (self.com_y * self.total_mass - y * mass) / old_mass
            q_old = self._quadrant(old_x, old_y)
            if self.children[q_old] is None:
                self.children[q_old] = _BHNode(*self._child_box(q_old))
            self.children[q_old].insert(old_idx, old_x, old_y, old_mass)

        q_new = self._quadrant(x, y)
        if self.children[q_new] is None:
            self.children[q_new] = _BHNode(*self._child_box(q_new))
        self.children[q_new].insert(idx, x, y, mass)

    def acceleration_on(
        self, x: float, y: float, theta: float
    ) -> tuple[float, float]:
        if self.total_mass == 0.0:
            return 0.0, 0.0
        dx = self.com_x - x
        dy = self.com_y - y
        dist2 = dx * dx + dy * dy
        if dist2 == 0.0:
            return 0.0, 0.0
        s = self.size
        if self.is_leaf or (s * s / dist2 < theta * theta):
            inv = _G_GAL * self.total_mass / (dist2 + _SOFT2) ** 1.5
            return inv * dx, inv * dy
        ax, ay = 0.0, 0.0
        for child in self.children:
            if child is not None:
                cax, cay = child.acceleration_on(x, y, theta)
                ax += cax
                ay += cay
        return ax, ay


def _build_tree(pos: np.ndarray, masses: np.ndarray) -> _BHNode:
    x_min, y_min = pos[:, 0].min(), pos[:, 1].min()
    x_max, y_max = pos[:, 0].max(), pos[:, 1].max()
    margin = max(x_max - x_min, y_max - y_min, 1.0) * 0.55
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    root = _BHNode(cx, cy, margin * 2.0)
    for i in range(len(masses)):
        root.insert(i, float(pos[i, 0]), float(pos[i, 1]), float(masses[i]))
    return root


def _compute_accelerations_bh(
    pos: np.ndarray, masses: np.ndarray, theta: float
) -> np.ndarray:
    """Compute accelerations using Barnes-Hut O(N log N) algorithm."""
    N = len(masses)
    tree = _build_tree(pos, masses)
    acc = np.zeros((N, 2), dtype=float)
    for i in range(N):
        ax, ay = tree.acceleration_on(float(pos[i, 0]), float(pos[i, 1]), theta)
        acc[i, 0] = ax
        acc[i, 1] = ay
    return acc


# ---------------------------------------------------------------------------
# Hernquist profile helpers
# ---------------------------------------------------------------------------

def _hernquist_mass(r: np.ndarray, M_total: float, a: float) -> np.ndarray:
    """M(r) = M_total * r^2 / (r + a)^2 — Hernquist enclosed mass."""
    return M_total * r ** 2 / (r + a) ** 2


def _circular_velocity(r: np.ndarray, M_total: float, a: float) -> np.ndarray:
    """v_circ = sqrt(G * M_enc / r) in galaxy units (G=1)."""
    M_enc = _hernquist_mass(r, M_total, a)
    return np.sqrt(_G_GAL * M_enc / (r + 1e-10))


def _sample_exponential_disk(n: int, r_d: float, rng: np.random.Generator) -> np.ndarray:
    """Sample radii from an exponential disk PDF: p(r) ∝ r * exp(-r/r_d).

    Uses inverse-CDF: CDF(r) = 1 - exp(-r/r_d) * (1 + r/r_d).
    Sampled via rejection sampling (simple and correct).
    """
    r_max = 6.0 * r_d
    r_samples: list[float] = []
    pdf_max = 1.0  # p(r) * r_d / r_d is proportional — find maximum
    # Peak of r*exp(-r/r_d) is at r=r_d
    while len(r_samples) < n:
        batch = 3 * (n - len(r_samples))
        r_try = rng.uniform(0.0, r_max, size=batch)
        p_try = r_try * np.exp(-r_try / r_d)
        p_max = r_d * math.exp(-1.0)  # maximum of r*exp(-r/r_d)
        u     = rng.uniform(0.0, p_max, size=batch)
        accepted = r_try[u < p_try]
        r_samples.extend(accepted[:n - len(r_samples)].tolist())
    return np.array(r_samples[:n])


def _init_disk_galaxy(
    n: int,
    M_total: float,
    a: float,
    r_d: float,
    center: tuple[float, float],
    v_bulk: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialise disk galaxy with circular orbits from Hernquist profile."""
    radii  = _sample_exponential_disk(n, r_d, rng)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n)

    px = center[0] + radii * np.cos(angles)
    py = center[1] + radii * np.sin(angles)
    pos = np.column_stack([px, py])

    v_circ = _circular_velocity(radii, M_total, a)
    # Tangential velocity (perpendicular to radial direction, counter-clockwise)
    vx = v_bulk[0] - v_circ * np.sin(angles)
    vy = v_bulk[1] + v_circ * np.cos(angles)
    vel = np.column_stack([vx, vy])

    masses = np.full(n, M_total / n)
    return pos, vel, masses


# ---------------------------------------------------------------------------
# Energy calculation
# ---------------------------------------------------------------------------

def _total_energy_galaxy(
    pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, theta: float = 0.7
) -> float:
    """Approximate total energy using BH tree for PE (fast)."""
    N = len(masses)
    # KE
    ke = 0.5 * float(np.sum(masses * np.sum(vel ** 2, axis=1)))
    # PE via BH (approximate)
    tree = _build_tree(pos, masses)
    pe = 0.0
    for i in range(N):
        # Self-contribution excluded — treat BH COM approach
        ax, ay = tree.acceleration_on(float(pos[i, 0]), float(pos[i, 1]), theta)
        # This gives acceleration, not potential. Use virial-like approx:
        # PE contribution from i in field of tree (rough): -0.5 * m_i * (r . a)
        # Exact PE requires pair sum; use BH pair summation approximation
    # Simplified direct PE for small N (still O(N^2) for large N)
    # Use exact pairwise for correctness
    for i in range(min(N, 200)):  # limit to avoid slowness for large N
        for j in range(i + 1, N):
            dr = pos[j] - pos[i]
            dist2 = float(np.dot(dr, dr))
            r = math.sqrt(dist2 + _SOFT2)
            pe -= _G_GAL * masses[i] * masses[j] / r
    # Scale PE to full N if we only sampled
    if N > 200:
        full_pairs  = N * (N - 1) / 2
        sampled_pairs = 200 * 199 / 2
        pe *= full_pairs / (sampled_pairs + 1e-30)
    return ke + pe


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_galaxy(
    n_particles: int = 500,
    galaxy_type: str = "disk",
    t_max: float = 5.0,
    n_steps: int = 200,
    theta: float = 0.5,
    seed: int = 42,
) -> PhysicsResult:
    r"""Simulate a 2D galaxy using Barnes-Hut N-body with leapfrog integration.

    Parameters
    ----------
    n_particles : int
        Number of star particles.
    galaxy_type : str
        ``'disk'``, ``'collision'`` (two galaxies), or ``'spiral'``.
    t_max : float
        Simulation time in Gyr (galaxy units).
    n_steps : int
        Number of leapfrog steps.
    theta : float
        Barnes-Hut opening angle (0 = exact, 1 = fast/approximate).
    seed : int
        RNG seed.

    Returns
    -------
    PhysicsResult
        arrays: t_gyr, x_final, y_final, vx_final, vy_final, E_total.
        scalars: n_particles, theta, energy_drift.
        animation_path: GIF of galaxy evolution (15 frames).
    """
    rng = np.random.default_rng(seed)
    dt_requested = t_max / n_steps

    # Cap dt to ensure numerical stability: maximum 0.01 Gyr per step.
    # If n_steps is too small for t_max, subdivide each "logical" step.
    _DT_MAX_GYR = 0.01   # kpc/Gyr units; orbital periods ~0.5 Gyr → ~50 steps/orbit
    dt = min(dt_requested, _DT_MAX_GYR)
    # Actual number of integration sub-steps (may be > n_steps)
    n_substeps = max(n_steps, int(math.ceil(t_max / dt)))
    dt = t_max / n_substeps

    # Galaxy parameters (galaxy units)
    M_total = 100.0  # 10^12 M_sun total
    a       = 2.0    # Hernquist scale radius (kpc)
    r_d     = 3.0    # disk scale radius (kpc)

    if galaxy_type == "disk" or galaxy_type == "spiral":
        pos, vel, masses = _init_disk_galaxy(
            n_particles, M_total, a, r_d,
            center=(0.0, 0.0), v_bulk=(0.0, 0.0), rng=rng,
        )

    elif galaxy_type == "collision":
        n_half = n_particles // 2
        n2     = n_particles - n_half
        sep    = 20.0   # kpc
        v_app  = -0.05  # km/s in galaxy units (50 km/s ~ 0.05 kpc/Gyr)

        pos1, vel1, m1 = _init_disk_galaxy(
            n_half, M_total / 2, a, r_d,
            center=(-sep / 2, 0.0), v_bulk=(v_app, 0.0), rng=rng,
        )
        pos2, vel2, m2 = _init_disk_galaxy(
            n2, M_total / 2, a, r_d,
            center=( sep / 2, 0.0), v_bulk=(-v_app, 0.0), rng=rng,
        )
        pos    = np.vstack([pos1, pos2])
        vel    = np.vstack([vel1, vel2])
        masses = np.concatenate([m1, m2])

    else:
        raise ValueError(
            f"Unknown galaxy_type '{galaxy_type}'. Choose 'disk', 'collision', or 'spiral'."
        )

    N = len(masses)

    # Angular momentum for colouring (initial)
    Lz_init = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]

    # Initial energy
    E_init = _total_energy_galaxy(pos, vel, masses, theta=0.7)

    # Store frames for animation (15 evenly-spaced)
    frame_interval = max(1, n_steps // 15)
    frame_pos: list[np.ndarray] = []
    frame_t:   list[float]      = []

    # Energy saved every 10 steps
    E_total: list[float] = []
    t_gyr:   list[float] = []

    # Initial acceleration
    acc = _compute_accelerations_bh(pos, masses, theta)

    # Leapfrog integration (n_substeps steps internally; output every n_substeps/n_steps)
    output_interval  = max(1, n_substeps // n_steps)
    energy_interval  = max(1, n_substeps // max(n_steps, 10))
    frame_interval   = max(1, n_substeps // 15)

    for step in range(n_substeps):
        # v_{i+1/2}
        vel_half = vel + 0.5 * dt * acc
        # r_{i+1}
        pos = pos + vel_half * dt
        # a_{i+1}
        acc_new = _compute_accelerations_bh(pos, masses, theta)
        # v_{i+1}
        vel = vel_half + 0.5 * dt * acc_new
        acc = acc_new

        t_cur = (step + 1) * dt

        if (step + 1) % frame_interval == 0 or step == n_substeps - 1:
            frame_pos.append(pos.copy())
            frame_t.append(t_cur)

        if (step + 1) % energy_interval == 0 or step == n_substeps - 1:
            E = _total_energy_galaxy(pos, vel, masses, theta=0.7)
            E_total.append(E)
            t_gyr.append(t_cur)

    # Energy drift: fractional range of total energy over the tracked steps
    # (measures leapfrog quality per step rather than long-time drift)
    E_final = _total_energy_galaxy(pos, vel, masses, theta=0.7)
    if len(E_total) >= 2:
        E_arr = np.array(E_total + [E_init])
        E_mean = float(np.mean(E_arr))
        energy_drift = float(np.max(np.abs(E_arr - E_mean))) / (abs(E_mean) + 1e-300)
    else:
        energy_drift = abs(E_final - E_init) / (abs(E_init) + 1e-300)

    arrays: dict[str, Any] = {
        "t_gyr":    t_gyr,
        "x_final":  pos[:, 0].tolist(),
        "y_final":  pos[:, 1].tolist(),
        "vx_final": vel[:, 0].tolist(),
        "vy_final": vel[:, 1].tolist(),
        "E_total":  E_total,
    }

    scalars: dict[str, float] = {
        "n_particles":  float(N),
        "theta":        float(theta),
        "energy_drift": float(energy_drift),
    }

    # --- Static plot: final positions coloured by initial Lz ---
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    Lz_norm = Lz_init
    Lz_abs_max = np.abs(Lz_norm).max() + 1e-30
    sc = ax.scatter(
        pos[:, 0], pos[:, 1],
        c=Lz_norm / Lz_abs_max, cmap="coolwarm",
        s=0.5, alpha=0.6, rasterized=True,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Initial L_z (normalised)", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    ax.set_xlabel("x (kpc)", color="white")
    ax.set_ylabel("y (kpc)", color="white")
    ax.set_title(
        f"Galaxy ({galaxy_type}) — final state  (N={N}, t={t_max:.1f} Gyr)",
        color="white",
    )
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("white")
    plot_path = save_figure(fig, f"galaxy_{galaxy_type}_final.png", subdir="advanced/galaxy")

    # --- Animation: GIF ---
    animation_path = _make_galaxy_gif(frame_pos, frame_t, galaxy_type, N)

    result = PhysicsResult(
        function_name="simulate_galaxy",
        equation_latex=(
            r"\ddot{\mathbf{r}}_i = -\nabla_i \sum_{j \neq i} "
            r"\frac{G m_j}{|\mathbf{r}_i - \mathbf{r}_j|}"
        ),
        parameters={
            "n_particles": n_particles,
            "galaxy_type": galaxy_type,
            "t_max":       t_max,
            "n_steps":     n_steps,
            "theta":       theta,
            "seed":        seed,
        },
        numerical_result={
            "energy_drift":  float(energy_drift),
            "n_particles":   N,
            "galaxy_type":   galaxy_type,
        },
        arrays=arrays,
        scalars=scalars,
        units={
            "t_gyr":    "Gyr",
            "x_final":  "kpc",
            "y_final":  "kpc",
            "vx_final": "kpc/Gyr",
            "vy_final": "kpc/Gyr",
        },
        assumptions=[
            "2D N-body simulation",
            f"Barnes-Hut θ={theta}",
            "Hernquist mass profile for circular velocities",
            "No gas physics, star formation, or feedback",
            f"Softening length = {_SOFT} kpc",
        ],
        plot_path=plot_path,
        animation_path=animation_path,
        metadata={
            "galaxy_type": galaxy_type,
            "category":    "advanced/galaxy",
        },
    )
    result.build_accuracy_statement()
    return result


def _make_galaxy_gif(
    frame_pos: list[np.ndarray],
    frame_t:   list[float],
    galaxy_type: str,
    N: int,
    fps: int = 5,
) -> str:
    """Create animated GIF of galaxy evolution (up to 15 frames)."""
    frames = frame_pos[:15]
    times  = frame_t[:15]

    all_pos = np.vstack(frames)
    x_lim   = (float(all_pos[:, 0].min()) * 1.1, float(all_pos[:, 0].max()) * 1.1)
    y_lim   = (float(all_pos[:, 1].min()) * 1.1, float(all_pos[:, 1].max()) * 1.1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x (kpc)", color="white")
    ax.set_ylabel("y (kpc)", color="white")
    ax.tick_params(colors="white")

    scat = ax.scatter([], [], s=0.3, c="white", alpha=0.5, rasterized=True)
    time_text = ax.text(
        0.02, 0.96, "", transform=ax.transAxes, color="white", fontsize=9,
    )

    def init():
        scat.set_offsets(np.empty((0, 2)))
        time_text.set_text("")
        return scat, time_text

    def animate(frame_idx: int):
        p = frames[frame_idx]
        scat.set_offsets(p)
        time_text.set_text(f"t = {times[frame_idx]:.2f} Gyr")
        return scat, time_text

    anim = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=len(frames), interval=int(1000 / fps), blit=False,
    )

    out_dir  = get_output_dir("advanced/galaxy")
    gif_path = str(out_dir / f"galaxy_{galaxy_type}.gif")
    writer   = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# TOOL_REGISTRY
# ---------------------------------------------------------------------------

register(
    name="simulate_galaxy",
    description=(
        "2D galaxy toy model using Barnes-Hut N-body with leapfrog integration. "
        "Supports disk, collision (two galaxies), and spiral initialisation. "
        "Produces final-state scatter plot and animated GIF."
    ),
    equation=(
        r"\ddot{\mathbf{r}}_i = -\nabla_i \sum_{j \neq i} "
        r"\frac{G m_j}{|\mathbf{r}_i - \mathbf{r}_j|}"
    ),
    category="advanced/galaxy",
    parameters={
        "n_particles": {
            "type": "int", "description": "Number of star particles",
            "default": 500, "min": 10,
        },
        "galaxy_type": {
            "type": "str", "description": "Galaxy type: disk|collision|spiral",
            "default": "disk",
        },
        "t_max": {
            "type": "float", "description": "Total simulation time (Gyr)",
            "default": 5.0, "min": 0.1, "unit": "Gyr",
        },
        "n_steps": {
            "type": "int", "description": "Number of leapfrog steps",
            "default": 200, "min": 10,
        },
        "theta": {
            "type": "float", "description": "Barnes-Hut opening angle",
            "default": 0.5, "min": 0.1, "max": 1.0,
        },
        "seed": {
            "type": "int", "description": "RNG seed for reproducibility",
            "default": 42,
        },
    },
    returns=(
        "arrays[t_gyr, x_final, y_final, vx_final, vy_final, E_total]; "
        "scalars[n_particles, theta, energy_drift]; "
        "metadata[galaxy_type]; plot_path; animation_path"
    ),
    fn=simulate_galaxy,
)
