"""
Mechanics Simulations — physics_engine.simulations.mechanics
=============================================================

Classical mechanics simulations using RK4 integration:

    simulate_projectile        — projectile motion with optional drag and wind
    simulate_double_pendulum   — chaotic double pendulum with energy monitoring
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure, save_csv, get_output_dir
from physics_engine._registry import register

# ---------------------------------------------------------------------------
# Internal RK4 helpers
# ---------------------------------------------------------------------------

def _rk4_step(f, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """Single RK4 step; returns y_{n+1}."""
    k1 = f(t, y)
    k2 = f(t + h / 2.0, y + (h / 2.0) * k1)
    k3 = f(t + h / 2.0, y + (h / 2.0) * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ---------------------------------------------------------------------------
# 1. simulate_projectile
# ---------------------------------------------------------------------------

def simulate_projectile(
    v0: float,
    angle_deg: float,
    mass: float = 1.0,
    drag_coeff: float = 0.0,
    wind_speed: float = 0.0,
    wind_angle_deg: float = 0.0,
    g: float = 9.81,
    t_max: Optional[float] = None,
    dt: float = 0.01,
) -> PhysicsResult:
    """Simulate projectile motion with optional drag and wind.

    Equations of motion (with drag):
        m * ax = -b * v_eff * vx_eff
        m * ay = -m*g - b * v_eff * vy_eff
    where v_eff = [vx - v_wind_x, vy - v_wind_y] accounts for wind.

    Without drag uses analytical solution for range / height / time.
    """
    theta = math.radians(angle_deg)
    vx0 = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)

    # Wind vector
    wind_theta = math.radians(wind_angle_deg)
    v_wind_x = wind_speed * math.cos(wind_theta)
    v_wind_y = wind_speed * math.sin(wind_theta)

    b = drag_coeff
    m = mass

    # --- Equations of motion (RHS) ---
    def f_projectile(t: float, y: np.ndarray) -> np.ndarray:
        # state: [x, y, vx, vy]
        vx, vy = y[2], y[3]
        dvx = vx - v_wind_x
        dvy = vy - v_wind_y
        speed_eff = math.sqrt(dvx ** 2 + dvy ** 2)
        if b == 0.0 or speed_eff == 0.0:
            ax = 0.0
            ay = -g
        else:
            ax = -(b / m) * speed_eff * dvx
            ay = -g - (b / m) * speed_eff * dvy
        return np.array([vx, vy, ax, ay])

    # Analytical values (no drag only)
    analytical_range: Optional[float] = None
    analytical_max_height: Optional[float] = None
    analytical_tof: Optional[float] = None
    if drag_coeff == 0.0:
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        analytical_range = (v0 ** 2 * math.sin(2.0 * theta)) / g if v0 > 0 else 0.0
        analytical_max_height = (v0 ** 2 * sin_t ** 2) / (2.0 * g) if v0 > 0 else 0.0
        analytical_tof = (2.0 * v0 * sin_t) / g if v0 > 0 else 0.0

    # --- Determine t_max ---
    if t_max is None:
        # Guard: 1000 * analytical tof or 1000 steps of dt if no analytical tof
        if analytical_tof is not None and analytical_tof > 0:
            t_guard = max(10.0 * analytical_tof, 1000 * dt)
        else:
            t_guard = 1000 * dt
    else:
        t_guard = t_max

    # --- Integrate ---
    state = np.array([0.0, 0.0, vx0, vy0])
    t_list = [0.0]
    states = [state.copy()]

    t_curr = 0.0
    step_count = 0
    max_steps = max(int(t_guard / dt) + 10, 10000)

    while step_count < max_steps:
        # Determine step
        h = min(dt, t_guard - t_curr)
        if h <= 0.0:
            break

        new_state = _rk4_step(f_projectile, t_curr, state, h)
        t_new = t_curr + h

        # Check if y just went negative (crossed ground)
        if new_state[1] < 0.0 and t_curr > 0.0:
            # Linear interpolation to find exact landing time
            y_curr = state[1]
            y_new = new_state[1]
            # t_land = t_curr + h * y_curr / (y_curr - y_new)
            if (y_curr - y_new) != 0.0:
                frac = y_curr / (y_curr - y_new)
                t_land = t_curr + h * frac
                # Interpolate state at landing
                state_land = state + frac * h * f_projectile(t_curr, state)
                state_land[1] = 0.0  # clamp y exactly to 0
                t_list.append(t_land)
                states.append(state_land)
            break

        state = new_state
        t_curr = t_new
        t_list.append(t_curr)
        states.append(state.copy())
        step_count += 1

        # If t_max was specified and we've reached it, stop
        if t_max is not None and t_curr >= t_guard - 1e-12:
            break
        # Auto-stop when y < 0 (after first bounce-over step, handled above)
        # also stop if t_max is None and we've gone beyond guard
        if t_max is None and t_curr >= t_guard:
            break

    t_arr = np.array(t_list)
    S = np.array(states)
    x_arr = S[:, 0]
    y_arr = S[:, 1]
    vx_arr = S[:, 2]
    vy_arr = S[:, 3]
    speed_arr = np.sqrt(vx_arr ** 2 + vy_arr ** 2)

    # --- Scalars ---
    numerical_range = float(x_arr[-1])
    max_height = float(np.max(y_arr))
    tof = float(t_arr[-1])

    scalars: dict = {
        "range_m": numerical_range,
        "max_height_m": max_height,
        "time_of_flight_s": tof,
    }
    if drag_coeff == 0.0:
        scalars["optimal_angle_deg"] = 45.0

    # Error vs analytical
    error_vs_anal: Optional[float] = None
    if drag_coeff == 0.0 and analytical_range is not None and analytical_range > 0:
        error_vs_anal = abs(numerical_range - analytical_range) / analytical_range

    # --- Assumptions ---
    if drag_coeff == 0.0:
        assumptions = [
            "No air resistance",
            "Constant gravitational field",
            "Point mass",
        ]
    else:
        assumptions = [
            "Quadratic (Newtonian) drag model",
            "Constant gravitational field",
            "Point mass",
            "Homogeneous wind field",
        ]

    # --- Static plot ---
    subdir = "mechanics/projectile"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title(
        rf"Projectile Trajectory  (v₀={v0:.3g} m/s, θ={angle_deg:.1f}°"
        + (f", drag b={drag_coeff:.3g}" if drag_coeff > 0 else "") + ")"
    )
    ax.plot(x_arr, y_arr, "b-", lw=2, label="Trajectory")
    # Launch marker
    ax.plot(x_arr[0], y_arr[0], "go", ms=8, label="Launch")
    # Landing marker
    ax.plot(x_arr[-1], y_arr[-1], "rs", ms=8, label=f"Landing ({numerical_range:.3g} m)")
    # Max height marker
    idx_peak = int(np.argmax(y_arr))
    ax.annotate(
        f"H={max_height:.3g} m",
        xy=(x_arr[idx_peak], y_arr[idx_peak]),
        xytext=(x_arr[idx_peak], y_arr[idx_peak] + max(max_height * 0.05, 0.1)),
        ha="center",
        fontsize=9,
        arrowprops=dict(arrowstyle="->", lw=1.0),
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_ylim(bottom=-0.05 * max(max_height, 1.0))
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    plot_path = save_figure(fig, "projectile.png", subdir=subdir)

    # --- GIF Animation ---
    gif_path = _make_projectile_gif(t_arr, x_arr, y_arr, subdir)

    # --- CSV ---
    csv_path = save_csv(
        {"t": t_arr, "x": x_arr, "y": y_arr, "vx": vx_arr,
         "vy": vy_arr, "speed": speed_arr},
        "projectile.csv",
        subdir=subdir,
    )

    # --- Build arrays dict (lists for JSON-serialisable PhysicsResult) ---
    arrays_dict: dict = {
        "t": t_arr.tolist(),
        "x": x_arr.tolist(),
        "y": y_arr.tolist(),
        "vx": vx_arr.tolist(),
        "vy": vy_arr.tolist(),
        "speed": speed_arr.tolist(),
    }

    result = PhysicsResult(
        function_name="simulate_projectile",
        equation_latex=r"\ddot{\mathbf{r}} = \mathbf{g} - \frac{b}{m}|\mathbf{v}|\mathbf{v}",
        parameters={
            "v0": v0, "angle_deg": angle_deg, "mass": mass,
            "drag_coeff": drag_coeff, "wind_speed": wind_speed,
            "wind_angle_deg": wind_angle_deg, "g": g,
            "t_max": t_max, "dt": dt,
        },
        numerical_result={"range_m": numerical_range, "max_height_m": max_height,
                          "time_of_flight_s": tof},
        arrays=arrays_dict,
        scalars=scalars,
        units={
            "v0": "m/s", "angle_deg": "deg", "mass": "kg",
            "drag_coeff": "kg/m", "wind_speed": "m/s",
            "range_m": "m", "max_height_m": "m", "time_of_flight_s": "s",
        },
        analytical_value=(
            {"range_m": analytical_range, "max_height_m": analytical_max_height,
             "time_of_flight_s": analytical_tof}
            if drag_coeff == 0.0 else None
        ),
        error_vs_analytical=error_vs_anal,
        assumptions=assumptions,
        plot_path=plot_path,
        animation_path=gif_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


def _make_projectile_gif(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    subdir: str,
    fps: int = 10,
    max_frames: int = 50,
) -> str:
    """Create a GIF animation of projectile motion. Returns absolute path."""
    n = len(t_arr)
    indices = np.linspace(0, n - 1, min(max_frames, n), dtype=int)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_xlim(float(np.min(x_arr)) - 0.5, float(np.max(x_arr)) + 1.0)
    y_range = float(np.max(y_arr))
    ax.set_ylim(-0.05 * max(y_range, 1.0), y_range * 1.15 + 0.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Projectile Motion")
    ax.grid(True, alpha=0.35)

    trail_line, = ax.plot([], [], "b-", lw=1.5, alpha=0.6)
    ball, = ax.plot([], [], "ro", ms=8)

    def init():
        trail_line.set_data([], [])
        ball.set_data([], [])
        return trail_line, ball

    def animate(frame_idx: int):
        i = indices[frame_idx]
        trail_line.set_data(x_arr[:i+1], y_arr[:i+1])
        ball.set_data([x_arr[i]], [y_arr[i]])
        return trail_line, ball

    anim = animation.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=len(indices),
        interval=int(1000 / fps),
        blit=True,
    )

    out_dir = get_output_dir(subdir)
    gif_path = str(out_dir / "projectile.gif")
    writer = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# 2. simulate_double_pendulum
# ---------------------------------------------------------------------------

def simulate_double_pendulum(
    L1: float = 1.0,
    L2: float = 1.0,
    m1: float = 1.0,
    m2: float = 1.0,
    theta1_0: float = 1.0,
    theta2_0: float = 0.5,
    omega1_0: float = 0.0,
    omega2_0: float = 0.0,
    t_max: float = 30.0,
    dt: float = 0.005,
    theta1_perturbation: Optional[float] = None,
) -> PhysicsResult:
    """Simulate the double pendulum using exact Lagrangian equations of motion.

    Equations (Lagrangian derivation):
        dω₁/dt = (-g(2m₁+m₂)sinθ₁ - m₂g sin(θ₁-2θ₂)
                  - 2sin(θ₁-θ₂)m₂(ω₂²L₂+ω₁²L₁cos(θ₁-θ₂)))
                 / (L₁(2m₁+m₂-m₂cos(2θ₁-2θ₂)))

        dω₂/dt = (2sin(θ₁-θ₂)(ω₁²L₁(m₁+m₂)+g(m₁+m₂)cosθ₁+ω₂²L₂m₂cos(θ₁-θ₂)))
                 / (L₂(2m₁+m₂-m₂cos(2θ₁-2θ₂)))
    """
    g = 9.81

    def _derivs(t: float, y: np.ndarray) -> np.ndarray:
        th1, th2, w1, w2 = y
        delta = th1 - th2
        sin_delta = math.sin(delta)
        cos_delta = math.cos(delta)

        denom = 2.0 * m1 + m2 - m2 * math.cos(2.0 * th1 - 2.0 * th2)

        dw1 = (
            -g * (2.0 * m1 + m2) * math.sin(th1)
            - m2 * g * math.sin(th1 - 2.0 * th2)
            - 2.0 * sin_delta * m2 * (w2 ** 2 * L2 + w1 ** 2 * L1 * cos_delta)
        ) / (L1 * denom)

        dw2 = (
            2.0 * sin_delta * (
                w1 ** 2 * L1 * (m1 + m2)
                + g * (m1 + m2) * math.cos(th1)
                + w2 ** 2 * L2 * m2 * cos_delta
            )
        ) / (L2 * denom)

        return np.array([w1, w2, dw1, dw2])

    def _energy(y: np.ndarray) -> float:
        th1, th2, w1, w2 = y
        KE = (
            0.5 * (m1 + m2) * L1 ** 2 * w1 ** 2
            + 0.5 * m2 * L2 ** 2 * w2 ** 2
            + m2 * L1 * L2 * w1 * w2 * math.cos(th1 - th2)
        )
        PE = (
            -(m1 + m2) * g * L1 * math.cos(th1)
            - m2 * g * L2 * math.cos(th2)
        )
        return KE + PE

    def _integrate(y0_arr: np.ndarray):
        """Integrate from t=0 to t=t_max with RK4."""
        n_steps = int(round(t_max / dt))
        t_list = [0.0]
        states = [y0_arr.copy()]
        energies = [_energy(y0_arr)]

        y = y0_arr.copy()
        t = 0.0
        for _ in range(n_steps):
            y = _rk4_step(_derivs, t, y, dt)
            t += dt
            t_list.append(t)
            states.append(y.copy())
            energies.append(_energy(y))

        return (
            np.array(t_list),
            np.array(states),
            np.array(energies),
        )

    # --- Primary integration ---
    y0 = np.array([theta1_0, theta2_0, omega1_0, omega2_0])
    t_arr, S, E_arr = _integrate(y0)

    theta1 = S[:, 0]
    theta2 = S[:, 1]
    omega1 = S[:, 2]
    omega2 = S[:, 3]

    # Cartesian positions
    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)

    # Energy drift
    E0 = float(E_arr[0])
    if abs(E0) > 1e-30:
        energy_drift_arr = (E_arr - E0) / abs(E0)
    else:
        energy_drift_arr = E_arr - E0
    max_drift = float(np.max(np.abs(energy_drift_arr)))

    scalars: dict = {
        "max_energy_drift": max_drift,
        "energy_conserved": 1.0 if max_drift < 0.01 else 0.0,
    }

    arrays_dict: dict = {
        "t": t_arr.tolist(),
        "theta1": theta1.tolist(),
        "theta2": theta2.tolist(),
        "omega1": omega1.tolist(),
        "omega2": omega2.tolist(),
        "x1": x1.tolist(),
        "y1": y1.tolist(),
        "x2": x2.tolist(),
        "y2": y2.tolist(),
        "energy": E_arr.tolist(),
    }

    # --- Perturbation run ---
    theta1_perturbed_arr: Optional[np.ndarray] = None
    theta2_perturbed_arr: Optional[np.ndarray] = None
    if theta1_perturbation is not None:
        y0_pert = np.array([theta1_0 + theta1_perturbation, theta2_0, omega1_0, omega2_0])
        _, S_pert, _ = _integrate(y0_pert)
        theta1_perturbed_arr = S_pert[:, 0]
        theta2_perturbed_arr = S_pert[:, 1]
        arrays_dict["theta1_perturbed"] = theta1_perturbed_arr.tolist()
        arrays_dict["theta2_perturbed"] = theta2_perturbed_arr.tolist()

    # --- Plots (2×2 subplot figure) ---
    subdir = "mechanics/double_pendulum"
    plot_path = _plot_double_pendulum(
        t_arr, theta1, theta2, omega1, x1, y1, x2, y2, E_arr, E0,
        theta1_perturbed_arr, subdir,
    )

    # --- GIF animation ---
    gif_path = _make_pendulum_gif(x1, y1, x2, y2, L1, L2, subdir)

    # --- CSV ---
    csv_path = save_csv(arrays_dict, "double_pendulum.csv", subdir=subdir)

    result = PhysicsResult(
        function_name="simulate_double_pendulum",
        equation_latex=(
            r"\frac{d\omega_1}{dt} = \frac{...}{L_1(2m_1+m_2-m_2\cos(2\theta_1-2\theta_2))}"
        ),
        parameters={
            "L1": L1, "L2": L2, "m1": m1, "m2": m2,
            "theta1_0": theta1_0, "theta2_0": theta2_0,
            "omega1_0": omega1_0, "omega2_0": omega2_0,
            "t_max": t_max, "dt": dt,
            "theta1_perturbation": theta1_perturbation,
        },
        numerical_result={
            "theta1_final": float(theta1[-1]),
            "theta2_final": float(theta2[-1]),
            "max_energy_drift": max_drift,
        },
        arrays=arrays_dict,
        scalars=scalars,
        units={
            "L1": "m", "L2": "m",
            "theta1": "rad", "theta2": "rad",
            "omega1": "rad/s", "omega2": "rad/s",
            "t": "s", "energy": "J",
        },
        assumptions=[
            "Rigid massless rods",
            "Point mass bobs",
            "No air resistance",
            "Exact Lagrangian equations (no small-angle approximation)",
        ],
        plot_path=plot_path,
        animation_path=gif_path,
        csv_path=csv_path,
    )
    result.build_accuracy_statement()
    return result


def _plot_double_pendulum(
    t_arr, theta1, theta2, omega1,
    x1, y1, x2, y2,
    E_arr, E0,
    theta1_perturbed, subdir,
) -> str:
    """Create a 2×2 subplot figure and save. Returns path."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Double Pendulum Simulation", fontsize=13)

    ax_traj = axes[0, 0]
    ax_phase = axes[0, 1]
    ax_energy = axes[1, 0]
    ax_sens = axes[1, 1]

    # --- Trajectory ---
    ax_traj.plot(x1, y1, "b-", lw=1.0, alpha=0.7, label="Bob 1")
    ax_traj.plot(x2, y2, "r-", lw=1.0, alpha=0.7, label="Bob 2")
    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.set_title("Bob Trajectories")
    ax_traj.legend(fontsize=8)
    ax_traj.grid(True, alpha=0.3)
    ax_traj.set_aspect("equal", adjustable="datalim")

    # --- Phase portrait ---
    ax_phase.plot(theta1, omega1, "g-", lw=0.8, alpha=0.8)
    ax_phase.set_xlabel(r"$\theta_1$ (rad)")
    ax_phase.set_ylabel(r"$\dot{\theta}_1$ (rad/s)")
    ax_phase.set_title(r"Phase Portrait ($\theta_1$ vs $\dot{\theta}_1$)")
    ax_phase.grid(True, alpha=0.3)

    # --- Energy vs time ---
    ax_energy.plot(t_arr, E_arr, "b-", lw=1.2, label="Total Energy")
    tol = 0.01 * abs(E0) if abs(E0) > 1e-30 else 0.01
    ax_energy.axhline(E0 + tol, color="orange", ls="--", lw=1.0, label="±1% band")
    ax_energy.axhline(E0 - tol, color="orange", ls="--", lw=1.0)
    ax_energy.set_xlabel("t (s)")
    ax_energy.set_ylabel("Energy (J)")
    ax_energy.set_title("Total Mechanical Energy vs Time")
    ax_energy.legend(fontsize=8)
    ax_energy.grid(True, alpha=0.3)

    # --- Sensitivity ---
    if theta1_perturbed is not None:
        ax_sens.plot(t_arr, theta1, "b-", lw=1.2, label=r"$\theta_1$ original")
        ax_sens.plot(t_arr, theta1_perturbed, "r--", lw=1.2,
                     label=r"$\theta_1$ perturbed")
        ax_sens.set_xlabel("t (s)")
        ax_sens.set_ylabel(r"$\theta_1$ (rad)")
        ax_sens.set_title("Sensitivity to Initial Conditions (Chaos)")
        ax_sens.legend(fontsize=8)
    else:
        ax_sens.plot(t_arr, theta1, "b-", lw=1.2)
        ax_sens.set_xlabel("t (s)")
        ax_sens.set_ylabel(r"$\theta_1$ (rad)")
        ax_sens.set_title(r"$\theta_1(t)$")
    ax_sens.grid(True, alpha=0.3)

    fig.tight_layout()
    path = save_figure(fig, "double_pendulum.png", subdir=subdir)
    return path


def _make_pendulum_gif(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    L1: float,
    L2: float,
    subdir: str,
    fps: int = 10,
    max_frames: int = 30,
) -> str:
    """Create a GIF of the double pendulum. Returns absolute path."""
    n = len(x1)
    indices = np.linspace(0, n - 1, min(max_frames, n), dtype=int)

    total_L = L1 + L2
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(-total_L * 1.1, total_L * 1.1)
    ax.set_ylim(-total_L * 1.1, total_L * 0.3)
    ax.set_aspect("equal")
    ax.set_title("Double Pendulum")
    ax.grid(True, alpha=0.25)

    line1, = ax.plot([], [], "b-o", lw=2, ms=6)
    line2, = ax.plot([], [], "r-o", lw=2, ms=6)
    trail2, = ax.plot([], [], "r-", lw=0.8, alpha=0.4)

    trail_x: list = []
    trail_y: list = []

    def init():
        line1.set_data([], [])
        line2.set_data([], [])
        trail2.set_data([], [])
        return line1, line2, trail2

    def animate(frame_idx: int):
        i = indices[frame_idx]
        line1.set_data([0, x1[i]], [0, y1[i]])
        line2.set_data([x1[i], x2[i]], [y1[i], y2[i]])
        trail_x.append(float(x2[i]))
        trail_y.append(float(y2[i]))
        # Keep trail to last 20 points
        tx = trail_x[-20:]
        ty = trail_y[-20:]
        trail2.set_data(tx, ty)
        return line1, line2, trail2

    anim = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=len(indices), interval=int(1000 / fps), blit=True,
    )

    out_dir = get_output_dir(subdir)
    gif_path = str(out_dir / "double_pendulum.gif")
    writer = animation.PillowWriter(fps=fps)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    return gif_path


# ---------------------------------------------------------------------------
# TOOL_REGISTRY — register both functions
# ---------------------------------------------------------------------------

register(
    name="simulate_projectile",
    description=(
        "Simulate projectile motion with optional quadratic drag and wind; "
        "uses RK4 integration and compares to analytical solution when drag=0."
    ),
    equation=r"\ddot{\mathbf{r}} = \mathbf{g} - \frac{b}{m}|\mathbf{v}|\mathbf{v}",
    category="simulations/mechanics",
    parameters={
        "v0": {
            "type": "float", "description": "Initial speed", "min": 0.0, "unit": "m/s",
        },
        "angle_deg": {
            "type": "float", "description": "Launch angle above horizontal",
            "min": 0.0, "max": 90.0, "unit": "deg",
        },
        "mass": {
            "type": "float", "description": "Projectile mass", "default": 1.0,
            "min": 1e-6, "unit": "kg",
        },
        "drag_coeff": {
            "type": "float", "description": "Drag coefficient b (F_drag = b*v²)",
            "default": 0.0, "min": 0.0, "unit": "kg/m",
        },
        "wind_speed": {
            "type": "float", "description": "Wind speed magnitude",
            "default": 0.0, "min": 0.0, "unit": "m/s",
        },
        "wind_angle_deg": {
            "type": "float", "description": "Wind direction angle from horizontal",
            "default": 0.0, "unit": "deg",
        },
        "g": {
            "type": "float", "description": "Gravitational acceleration",
            "default": 9.81, "min": 0.01, "unit": "m/s²",
        },
        "t_max": {
            "type": "float",
            "description": "Maximum simulation time (None = integrate until y<0)",
            "default": None, "unit": "s",
        },
        "dt": {
            "type": "float", "description": "RK4 time step", "default": 0.01,
            "min": 1e-6, "unit": "s",
        },
    },
    returns=(
        "arrays['t','x','y','vx','vy','speed'], "
        "scalars['range_m','max_height_m','time_of_flight_s','optimal_angle_deg'], "
        "error_vs_analytical (no-drag only), plot_path, animation_path, csv_path"
    ),
    fn=simulate_projectile,
)

register(
    name="simulate_double_pendulum",
    description=(
        "Simulate the chaotic double pendulum using exact Lagrangian equations; "
        "monitors energy conservation and optionally shows sensitivity to initial conditions."
    ),
    equation=(
        r"\frac{d\omega_1}{dt} = \frac{...}{L_1(2m_1+m_2-m_2\cos(2\theta_1-2\theta_2))}"
    ),
    category="simulations/mechanics",
    parameters={
        "L1": {"type": "float", "description": "Length of rod 1", "default": 1.0,
               "min": 0.01, "unit": "m"},
        "L2": {"type": "float", "description": "Length of rod 2", "default": 1.0,
               "min": 0.01, "unit": "m"},
        "m1": {"type": "float", "description": "Mass of bob 1", "default": 1.0,
               "min": 1e-6, "unit": "kg"},
        "m2": {"type": "float", "description": "Mass of bob 2", "default": 1.0,
               "min": 1e-6, "unit": "kg"},
        "theta1_0": {"type": "float", "description": "Initial angle of rod 1",
                     "default": 1.0, "unit": "rad"},
        "theta2_0": {"type": "float", "description": "Initial angle of rod 2",
                     "default": 0.5, "unit": "rad"},
        "omega1_0": {"type": "float", "description": "Initial angular velocity of rod 1",
                     "default": 0.0, "unit": "rad/s"},
        "omega2_0": {"type": "float", "description": "Initial angular velocity of rod 2",
                     "default": 0.0, "unit": "rad/s"},
        "t_max": {"type": "float", "description": "Simulation duration",
                  "default": 30.0, "min": 0.1, "unit": "s"},
        "dt": {"type": "float", "description": "RK4 time step (0.005 recommended)",
               "default": 0.005, "min": 1e-5, "unit": "s"},
        "theta1_perturbation": {
            "type": "float",
            "description": "If set, run a second simulation perturbed by this amount in θ₁",
            "default": None, "unit": "rad",
        },
    },
    returns=(
        "arrays['t','theta1','theta2','omega1','omega2','x1','y1','x2','y2','energy',"
        "'theta1_perturbed','theta2_perturbed' (if perturbed)], "
        "scalars['max_energy_drift','energy_conserved'], plot_path, animation_path, csv_path"
    ),
    fn=simulate_double_pendulum,
)
