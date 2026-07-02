"""Wave physics simulations — interference, standing waves, Doppler effect."""

import numpy as np
from typing import Any, Dict, List

_MAX_PTS = 500


def _ds(arr: np.ndarray, n: int = _MAX_PTS) -> List[float]:
    if len(arr) <= n:
        return arr.tolist()
    idx = np.round(np.linspace(0, len(arr) - 1, n)).astype(int)
    return arr[idx].tolist()


# ── Multi-slit interference ────────────────────────────────────────────────────

def wave_interference(
    n_slits: int = 2,
    wavelength_nm: float = 500.0,
    slit_sep_um: float = 10.0,
    slit_width_um: float = 2.0,
    screen_dist_m: float = 1.0,
) -> Dict[str, Any]:
    """
    Far-field intensity pattern for N coherent slits.

    Total intensity = (single-slit envelope) × (N-slit grating factor)

    Single-slit: I_single = sinc²(β)   where β = π·a·sinθ/λ
    N-slit grating: I_multi = sin²(Nδ/2) / sin²(δ/2)  where δ = 2π·d·sinθ/λ
    """
    lam  = wavelength_nm * 1e-9   # m
    d    = slit_sep_um   * 1e-6   # m
    a    = slit_width_um * 1e-6   # m

    # Angular range: ±4 primary maxima from central peak
    theta_max = min(np.arcsin(min(4 * lam / d, 0.99)), np.radians(45))
    theta = np.linspace(-theta_max, theta_max, _MAX_PTS * 2)

    sin_t = np.sin(theta)

    # Single-slit envelope
    beta  = np.pi * a * sin_t / lam
    with np.errstate(divide="ignore", invalid="ignore"):
        I_single = np.where(np.abs(beta) < 1e-12, 1.0, (np.sin(beta) / beta)**2)

    # N-slit grating factor
    delta = np.pi * d * sin_t / lam
    with np.errstate(divide="ignore", invalid="ignore"):
        numer = np.sin(n_slits * delta)
        denom = np.sin(delta)
        grating = np.where(
            np.abs(denom) < 1e-12,
            float(n_slits)**2,
            (numer / denom)**2,
        )

    I_total   = I_single * grating
    I_norm    = I_total / float(n_slits**2)   # normalise so central max = 1

    # Physical screen position
    y_screen  = screen_dist_m * np.tan(theta) * 1e3  # mm

    # Primary maxima positions (d·sinθ = m·λ)
    m_max     = int(d / lam)
    max_pos   = [round(screen_dist_m * np.tan(np.arcsin(m * lam / d)) * 1e3, 3)
                 for m in range(1, m_max + 1)
                 if m * lam / d < 0.99]

    return {
        "series": [
            {
                "id": "intensity", "name": "Intensity Pattern",
                "x": _ds(y_screen), "y": _ds(I_norm),
                "x_label": "Screen Position (mm)", "y_label": "Normalised Intensity",
            },
            {
                "id": "envelope", "name": "Single-Slit Envelope",
                "x": _ds(y_screen), "y": _ds(I_single),
                "x_label": "Screen Position (mm)", "y_label": "Normalised Intensity",
            },
        ],
        "scalars": {
            "fringe_spacing_mm":     round(float(screen_dist_m * lam / d * 1e3), 4),
            "first_min_single_mm":   round(float(screen_dist_m * lam / a * 1e3), 4),
            "primary_maxima_mm":     max_pos[:5],
            "n_visible_fringes":     len(max_pos),
        },
    }


# ── Standing waves on a string ─────────────────────────────────────────────────

def standing_waves(
    L: float = 1.0,
    tension: float = 10.0,
    mu: float = 0.01,
    n_modes: int = 4,
) -> Dict[str, Any]:
    """
    Standing wave modes on a fixed-fixed string.

    Wave speed: v = √(T/μ)
    Frequencies: fₙ = n·v/(2L)  for n = 1, 2, 3, …
    Shapes: yₙ(x) = sin(nπx/L)
    """
    v     = np.sqrt(tension / mu)
    x     = np.linspace(0, L, _MAX_PTS)

    series: List[Dict] = []
    freqs: List[float] = []

    for n in range(1, n_modes + 1):
        fn  = n * v / (2 * L)
        freqs.append(round(float(fn), 4))
        yn  = np.sin(n * np.pi * x / L)
        series.append({
            "id": f"mode_{n}", "name": f"Mode n={n}  ({fn:.2f} Hz)",
            "x": x.tolist(), "y": yn.tolist(),
            "x_label": "Position (m)", "y_label": "Amplitude (normalised)",
        })

    # Time-domain snapshot at t = 1/(4f1) for each mode
    t_snap = 1.0 / (4 * freqs[0]) if freqs[0] > 0 else 0.25
    series.append({
        "id": "superposition", "name": "Superposition (t snapshot)",
        "x": x.tolist(),
        "y": (sum(np.sin(n * np.pi * x / L) * np.cos(2 * np.pi * freqs[n - 1] * t_snap)
                  for n in range(1, n_modes + 1)) / n_modes).tolist(),
        "x_label": "Position (m)", "y_label": "Amplitude (normalised)",
    })

    return {
        "series": series,
        "scalars": {
            "wave_speed_m_s":        round(float(v), 4),
            "fundamental_freq_Hz":   freqs[0],
            "harmonic_freqs_Hz":     freqs,
            "fundamental_wavelength_m": round(float(2 * L), 4),
        },
    }


# ── Doppler effect ─────────────────────────────────────────────────────────────

def doppler_effect(
    f0: float = 440.0,
    v_medium: float = 343.0,
    relativistic: bool = False,
) -> Dict[str, Any]:
    """
    Observed frequency vs. source velocity for a moving source.

    Classical:     f_obs = f₀ · v_medium / (v_medium − v_s)
    Relativistic:  f_obs = f₀ · √((1 + β)/(1 − β))  where β = v_s/c

    v_s > 0 → source approaching observer.
    """
    c = 2.99792458e8  # m/s

    if relativistic:
        v_max    = 0.99 * v_medium
        label    = "Source Velocity (fraction of c)"
        v_s_arr  = np.linspace(-v_max, v_max, _MAX_PTS)
        beta     = v_s_arr / c
        f_obs    = f0 * np.sqrt((1 + beta) / (1 - beta + 1e-30))
        v_plot   = (v_s_arr / c).tolist()
    else:
        v_max   = 0.99 * v_medium
        v_s_arr = np.linspace(-v_max, v_max, _MAX_PTS)
        label   = "Source Velocity (m/s)"
        f_obs   = f0 * v_medium / (v_medium - v_s_arr)
        v_plot  = v_s_arr.tolist()

    # Mach number
    mach = v_s_arr / v_medium

    return {
        "series": [
            {
                "id": "frequency", "name": "Observed Frequency",
                "x": v_plot, "y": f_obs.tolist(),
                "x_label": label, "y_label": "Observed Frequency (Hz)",
            },
            {
                "id": "mach", "name": "Mach Number",
                "x": v_plot, "y": mach.tolist(),
                "x_label": label, "y_label": "Mach Number",
            },
        ],
        "scalars": {
            "source_freq_Hz":         round(f0, 4),
            "f_at_v_medium_half_Hz":  round(float(f_obs[3 * _MAX_PTS // 4]), 4),
            "f_at_approach_max_Hz":   round(float(f_obs[-1]), 4),
            "f_at_recede_max_Hz":     round(float(f_obs[0]),  4),
            "sonic_boom_occurs":      bool(np.any(mach >= 1.0)),
        },
    }
