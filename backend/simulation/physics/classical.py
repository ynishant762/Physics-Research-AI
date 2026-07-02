"""Classical mechanics simulations — projectile, harmonic oscillator, double pendulum."""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Any, Dict, List

_MAX_PTS = 500  # max series length; downsample if exceeded


def _downsample(arr: np.ndarray, n: int = _MAX_PTS) -> List[float]:
    if len(arr) <= n:
        return arr.tolist()
    idx = np.round(np.linspace(0, len(arr) - 1, n)).astype(int)
    return arr[idx].tolist()


# ── Projectile motion ─────────────────────────────────────────────────────────

def projectile_motion(
    v0: float = 30.0,
    angle_deg: float = 45.0,
    mass: float = 1.0,
    drag: float = 0.0,
    g: float = 9.81,
) -> Dict[str, Any]:
    """
    2D projectile trajectory with optional linear air drag.

    Drag force: F_drag = -drag * v * v̂  (proportional to speed)
    """
    angle = np.radians(angle_deg)
    vx0   = v0 * np.cos(angle)
    vy0   = v0 * np.sin(angle)

    def rhs(t, s):
        _, y, vx, vy = s
        spd = np.hypot(vx, vy)
        k   = drag / mass
        return [vx, vy, -k * vx * spd, -g - k * vy * spd]

    def hit_ground(t, s):
        return s[1]
    hit_ground.terminal  = True
    hit_ground.direction = -1

    t_guess = max(2 * vy0 / g * 4, 1.0)
    sol = solve_ivp(
        rhs, [0, t_guess], [0.0, 0.0, vx0, vy0],
        events=hit_ground, max_step=t_guess / 400,
        rtol=1e-6, atol=1e-8,
    )

    t_arr = sol.t
    x_arr = sol.y[0]
    y_arr = np.maximum(sol.y[1], 0.0)

    # Energy at each step
    speed_arr = np.hypot(sol.y[2], sol.y[3])
    KE = 0.5 * mass * speed_arr**2
    PE = mass * g * y_arr

    return {
        "series": [
            {
                "id": "trajectory", "name": "Trajectory",
                "x": _downsample(x_arr), "y": _downsample(y_arr),
                "x_label": "Horizontal Distance (m)", "y_label": "Height (m)",
            },
            {
                "id": "energy", "name": "Kinetic Energy",
                "x": _downsample(t_arr), "y": _downsample(KE),
                "x_label": "Time (s)", "y_label": "Kinetic Energy (J)",
            },
        ],
        "scalars": {
            "max_height_m":     round(float(np.max(y_arr)), 4),
            "range_m":          round(float(x_arr[-1]),     4),
            "time_of_flight_s": round(float(t_arr[-1]),     4),
            "initial_KE_J":     round(float(KE[0]),          4),
        },
    }


# ── Damped / driven harmonic oscillator ───────────────────────────────────────

def harmonic_oscillator(
    omega0: float = 2.0,
    gamma:  float = 0.1,
    F0:     float = 0.0,
    omega_d:float = 2.0,
    x0:     float = 1.0,
    v0:     float = 0.0,
    t_max:  float = 20.0,
) -> Dict[str, Any]:
    """
    Damped, driven harmonic oscillator: x'' + 2γx' + ω₀²x = F₀cos(ω_d t)

    Regime detection:
      γ < ω₀  → underdamped  (oscillatory decay)
      γ = ω₀  → critical      (fastest non-oscillatory return)
      γ > ω₀  → overdamped    (slow non-oscillatory return)
    """
    def rhs(t, s):
        x, v = s
        return [v, F0 * np.cos(omega_d * t) - 2 * gamma * v - omega0**2 * x]

    sol = solve_ivp(rhs, [0, t_max], [x0, v0],
                    max_step=t_max / 400, rtol=1e-8, atol=1e-10)

    t   = sol.t
    x   = sol.y[0]
    v   = sol.y[1]
    E   = 0.5 * v**2 + 0.5 * omega0**2 * x**2   # normalised energy

    if gamma < omega0 * 0.99:
        regime = "underdamped"
    elif gamma < omega0 * 1.01:
        regime = "critical"
    else:
        regime = "overdamped"

    # Amplitude spectrum via FFT (steady state: last 50% of series)
    half = len(t) // 2
    dt   = float(np.mean(np.diff(t[half:])))
    freqs = np.fft.rfftfreq(len(t[half:]), d=dt) * 2 * np.pi  # rad/s
    amp   = np.abs(np.fft.rfft(x[half:])) / len(t[half:]) * 2

    return {
        "series": [
            {
                "id": "displacement", "name": "Displacement x(t)",
                "x": _downsample(t), "y": _downsample(x),
                "x_label": "Time (s)", "y_label": "Displacement (m)",
            },
            {
                "id": "energy", "name": "Energy E(t)",
                "x": _downsample(t), "y": _downsample(E),
                "x_label": "Time (s)", "y_label": "Energy (normalised J)",
            },
            {
                "id": "spectrum", "name": "Amplitude Spectrum",
                "x": _downsample(freqs), "y": _downsample(amp),
                "x_label": "Angular Frequency (rad/s)", "y_label": "Amplitude (m)",
            },
        ],
        "scalars": {
            "natural_freq_rad_s":  round(float(omega0), 4),
            "damped_freq_rad_s":   round(float(np.sqrt(max(omega0**2 - gamma**2, 0))), 4),
            "quality_factor":      round(float(omega0 / (2 * gamma)) if gamma > 0 else float("inf"), 4),
            "regime":              regime,
        },
    }


# ── Double pendulum ───────────────────────────────────────────────────────────

def double_pendulum(
    L1: float = 1.0,
    L2: float = 1.0,
    m1: float = 1.0,
    m2: float = 1.0,
    theta1_0: float = 120.0,
    theta2_0: float = -10.0,
    t_max: float = 10.0,
) -> Dict[str, Any]:
    """
    Chaotic double pendulum — exact Lagrangian equations of motion.

    State: [θ₁, θ₂, ω₁, ω₂]
    """
    g  = 9.81
    th1 = np.radians(theta1_0)
    th2 = np.radians(theta2_0)

    def rhs(t, s):
        a1, a2, w1, w2 = s
        da = a1 - a2
        denom = 2 * m1 + m2 - m2 * np.cos(2 * da)

        da1 = (
            -g * (2 * m1 + m2) * np.sin(a1)
            - m2 * g * np.sin(a1 - 2 * a2)
            - 2 * np.sin(da) * m2 * (w2**2 * L2 + w1**2 * L1 * np.cos(da))
        ) / (L1 * denom)

        da2 = (
            2 * np.sin(da) * (
                w1**2 * L1 * (m1 + m2)
                + g * (m1 + m2) * np.cos(a1)
                + w2**2 * L2 * m2 * np.cos(da)
            )
        ) / (L2 * denom)

        return [w1, w2, da1, da2]

    sol = solve_ivp(
        rhs, [0, t_max], [th1, th2, 0.0, 0.0],
        method="RK45", max_step=t_max / 600,
        rtol=1e-9, atol=1e-11,
    )

    t   = sol.t
    a1  = sol.y[0]
    a2  = sol.y[1]

    # Cartesian coordinates of both bobs
    x1 =  L1 * np.sin(a1)
    y1 = -L1 * np.cos(a1)
    x2 = x1 + L2 * np.sin(a2)
    y2 = y1 - L2 * np.cos(a2)

    return {
        "series": [
            {
                "id": "bob1_trace", "name": "Bob 1 Trace",
                "x": _downsample(x1), "y": _downsample(y1),
                "x_label": "x (m)", "y_label": "y (m)",
            },
            {
                "id": "bob2_trace", "name": "Bob 2 Trace",
                "x": _downsample(x2), "y": _downsample(y2),
                "x_label": "x (m)", "y_label": "y (m)",
            },
            {
                "id": "theta1", "name": "θ₁(t)",
                "x": _downsample(t), "y": _downsample(np.degrees(a1)),
                "x_label": "Time (s)", "y_label": "θ₁ (degrees)",
            },
            {
                "id": "theta2", "name": "θ₂(t)",
                "x": _downsample(t), "y": _downsample(np.degrees(a2)),
                "x_label": "Time (s)", "y_label": "θ₂ (degrees)",
            },
        ],
        "scalars": {
            "max_reach_m":         round(float(L1 + L2), 4),
            "bob2_max_height_m":   round(float(np.max(y2)), 4),
            "bob2_min_height_m":   round(float(np.min(y2)), 4),
        },
    }


# ── Three-body gravitational problem ──────────────────────────────────────────

def three_body(
    m1: float = 1.0,
    m2: float = 1.0,
    m3: float = 1.0,
    G: float = 1.0,
    t_max: float = 20.0,
) -> Dict[str, Any]:
    """
    Three-body gravitational problem via RK45.

    Default initial conditions implement the Chenciner-Montgomery figure-8
    choreography (G = m₁ = m₂ = m₃ = 1, T ≈ 6.326).  Changing masses
    breaks the periodicity and introduces chaotic behaviour.
    """
    # Figure-8 choreography — Chenciner & Montgomery (2000)
    x0 = np.array([
         0.97000436, -0.24308753,   # body 1  x, y
        -0.97000436,  0.24308753,   # body 2  x, y
         0.0,         0.0,          # body 3  x, y
         0.46620369,  0.43236573,   # body 1  vx, vy
         0.46620369,  0.43236573,   # body 2  vx, vy
        -0.93240737, -0.86473146,   # body 3  vx, vy
    ])

    masses = np.array([m1, m2, m3])

    def rhs(t, s):
        r = s[:6].reshape(3, 2)
        v = s[6:].reshape(3, 2)
        a = np.zeros((3, 2))
        for i in range(3):
            for j in range(3):
                if i != j:
                    dr = r[j] - r[i]
                    dist3 = (dr @ dr + 1e-20) ** 1.5
                    a[i] += G * masses[j] * dr / dist3
        return np.concatenate([v.ravel(), a.ravel()])

    sol = solve_ivp(
        rhs, [0, t_max], x0,
        method="RK45", max_step=t_max / 2000,
        rtol=1e-10, atol=1e-12,
    )

    t, s = sol.t, sol.y
    x1, y1 = s[0], s[1]
    x2, y2 = s[2], s[3]
    x3, y3 = s[4], s[5]
    v1 = np.stack([s[6], s[7]], axis=1)
    v2 = np.stack([s[8], s[9]], axis=1)
    v3 = np.stack([s[10], s[11]], axis=1)

    KE = 0.5 * (m1 * np.sum(v1**2, axis=1)
              + m2 * np.sum(v2**2, axis=1)
              + m3 * np.sum(v3**2, axis=1))
    r12 = np.hypot(x2 - x1, y2 - y1) + 1e-30
    r13 = np.hypot(x3 - x1, y3 - y1) + 1e-30
    r23 = np.hypot(x3 - x2, y3 - y2) + 1e-30
    PE  = -G * (m1*m2/r12 + m1*m3/r13 + m2*m3/r23)
    E   = KE + PE

    drift = abs((E[-1] - E[0]) / E[0]) * 100 if abs(E[0]) > 1e-10 else 0.0

    return {
        "series": [
            {
                "id": "body1", "name": "Body 1",
                "x": _downsample(x1), "y": _downsample(y1),
                "x_label": "x", "y_label": "y",
            },
            {
                "id": "body2", "name": "Body 2",
                "x": _downsample(x2), "y": _downsample(y2),
                "x_label": "x", "y_label": "y",
            },
            {
                "id": "body3", "name": "Body 3",
                "x": _downsample(x3), "y": _downsample(y3),
                "x_label": "x", "y_label": "y",
            },
            {
                "id": "energy", "name": "Total Energy",
                "x": _downsample(t), "y": _downsample(E),
                "x_label": "Time", "y_label": "Energy",
            },
        ],
        "scalars": {
            "integration_steps": int(len(t)),
            "t_final": round(float(t[-1]), 3),
            "energy_drift_pct": round(float(drift), 6),
        },
    }
