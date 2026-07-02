"""Thermodynamics simulations — Maxwell-Boltzmann, heat diffusion, PV diagram."""

import numpy as np
from typing import Any, Dict, List, Optional

_MAX_PTS = 500
_KB  = 1.380649e-23    # J/K  Boltzmann constant
_AMU = 1.66053906660e-27  # kg  atomic mass unit
_R   = 8.314462618     # J/(mol·K)  gas constant


def _ds(arr: np.ndarray, n: int = _MAX_PTS) -> List[float]:
    if len(arr) <= n:
        return arr.tolist()
    idx = np.round(np.linspace(0, len(arr) - 1, n)).astype(int)
    return arr[idx].tolist()


# ── Maxwell-Boltzmann speed distribution ──────────────────────────────────────

def maxwell_boltzmann(
    T_K: float = 300.0,
    mass_amu: float = 4.0,
    T2_K: float = 0.0,
    T3_K: float = 0.0,
) -> Dict[str, Any]:
    """
    f(v) = 4π(m/2πk_BT)^(3/2) · v² · exp(−mv²/2k_BT)

    Characteristic speeds:
      Most probable: v_p = √(2k_BT/m)
      Mean:          v̄  = √(8k_BT/πm)
      RMS:           v_rms = √(3k_BT/m)
    """
    m    = mass_amu * _AMU

    def _mb(v: np.ndarray, T: float) -> np.ndarray:
        A = 4 * np.pi * (m / (2 * np.pi * _KB * T))**1.5
        return A * v**2 * np.exp(-m * v**2 / (2 * _KB * T))

    def _speeds(T: float):
        vp   = np.sqrt(2 * _KB * T / m)
        vmean = np.sqrt(8 * _KB * T / (np.pi * m))
        vrms  = np.sqrt(3 * _KB * T / m)
        return vp, vmean, vrms

    # Choose velocity range to cover up to 4× v_rms of the highest-T case
    T_max   = max(T_K, T2_K or 0, T3_K or 0)
    v_max   = 5.0 * np.sqrt(3 * _KB * T_max / m)
    v       = np.linspace(0.0, v_max, _MAX_PTS)

    series: List[Dict] = []
    temps   = [(T_K, "T1")]
    if T2_K > 0:
        temps.append((T2_K, "T2"))
    if T3_K > 0:
        temps.append((T3_K, "T3"))

    scalars: Dict[str, Any] = {}

    for T, label in temps:
        f    = _mb(v, T)
        vp, vmean, vrms = _speeds(T)
        series.append({
            "id": f"f_{label}", "name": f"f(v) at {T:.0f} K",
            "x": _ds(v), "y": _ds(f),
            "x_label": "Speed (m/s)", "y_label": "f(v)  [s/m]",
        })
        scalars[f"{label}_most_probable_m_s"] = round(float(vp), 2)
        scalars[f"{label}_mean_speed_m_s"]    = round(float(vmean), 2)
        scalars[f"{label}_rms_speed_m_s"]     = round(float(vrms), 2)

    return {"series": series, "scalars": scalars}


# ── 1D Heat diffusion (finite differences) ─────────────────────────────────────

def heat_diffusion_1d(
    L: float = 1.0,
    alpha: float = 1.1e-4,
    T_left: float = 100.0,
    T_right: float = 0.0,
    T_init: float = 0.0,
    t_final: float = 300.0,
    n_snap: int = 5,
) -> Dict[str, Any]:
    """
    Forward-time centred-space (FTCS) finite-difference solution to
    ∂T/∂t = α·∂²T/∂x²  with Dirichlet boundary conditions.

    Stability: Δt ≤ Δx²/(2α)  — enforced automatically.
    """
    Nx   = 100                          # spatial grid points
    dx   = L / (Nx - 1)
    x    = np.linspace(0, L, Nx)

    # Maximum stable Δt, then compute number of steps
    dt   = 0.4 * dx**2 / alpha          # safety factor 0.4 < 0.5
    Nt   = int(t_final / dt) + 1
    dt   = t_final / Nt                 # adjust to hit t_final exactly

    T    = np.full(Nx, T_init, dtype=float)
    T[0] = T_left
    T[-1]= T_right

    r    = alpha * dt / dx**2           # Courant number (< 0.5 by construction)

    snap_times   = np.linspace(0, t_final, n_snap)
    next_snap_idx = 1
    series: List[Dict] = [
        {"id": "t=0", "name": f"t = 0 s",
         "x": x.tolist(), "y": T.tolist(),
         "x_label": "Position (m)", "y_label": "Temperature (°C)"},
    ]

    for step in range(Nt):
        T_new      = T.copy()
        T_new[1:-1]= T[1:-1] + r * (T[2:] - 2 * T[1:-1] + T[:-2])
        T_new[0]   = T_left
        T_new[-1]  = T_right
        T           = T_new

        t_now = (step + 1) * dt
        if next_snap_idx < n_snap and t_now >= snap_times[next_snap_idx] - 1e-9:
            series.append({
                "id": f"t={t_now:.1f}",
                "name": f"t = {t_now:.1f} s",
                "x": x.tolist(), "y": T.tolist(),
                "x_label": "Position (m)", "y_label": "Temperature (°C)",
            })
            next_snap_idx += 1

    # Steady-state: linear interpolation between boundary conditions
    T_ss = T_left + (T_right - T_left) * x / L
    series.append({
        "id": "steady_state", "name": "Steady state (analytic)",
        "x": x.tolist(), "y": T_ss.tolist(),
        "x_label": "Position (m)", "y_label": "Temperature (°C)",
    })

    # Thermal diffusion length at t_final
    diff_len = np.sqrt(alpha * t_final)

    return {
        "series": series,
        "scalars": {
            "thermal_diffusivity_m2_s": alpha,
            "diffusion_length_m":       round(float(diff_len), 6),
            "courant_number":           round(float(r), 4),
            "n_timesteps":              Nt,
            "stability":                "stable" if r < 0.5 else "UNSTABLE",
        },
    }


# ── Ideal gas PV diagram ───────────────────────────────────────────────────────

def ideal_gas_pv(
    n_mol: float = 1.0,
    T0_K: float = 300.0,
    V0_L: float = 22.4,
    gamma: float = 1.4,
    V_max_factor: float = 3.0,
) -> Dict[str, Any]:
    """
    PV diagram showing four thermodynamic processes from state (V₀, P₀, T₀):

      Isothermal:   PV = nRT₀  →  P = nRT₀/V
      Adiabatic:    PV^γ = const  →  P = P₀(V₀/V)^γ
      Isobaric:     P = P₀  (constant pressure)
      Isochoric:    V = V₀  (constant volume)
    """
    V0  = V0_L * 1e-3    # m³
    P0  = n_mol * _R * T0_K / V0   # Pa  (initial pressure)

    V   = np.linspace(V0, V0 * V_max_factor, _MAX_PTS)
    V_L = V * 1e3        # convert to litres for display

    # Isothermal: T = T₀
    P_iso   = n_mol * _R * T0_K / V
    T_iso   = np.full_like(V, T0_K)

    # Adiabatic: PV^γ = P₀V₀^γ
    C_ad    = P0 * V0**gamma
    P_ad    = C_ad / V**gamma
    T_ad    = P_ad * V / (n_mol * _R)

    # Isobaric: P = P₀
    P_isobar = np.full_like(V, P0)
    T_isobar = P0 * V / (n_mol * _R)

    # Isochoric: V = V₀ (show as a vertical line from P₀ to 0.3·P₀)
    P_range = np.linspace(0.3 * P0, P0, 50)
    V_isoV  = np.full_like(P_range, V0 * 1e3)

    P_kPa = lambda arr: (arr / 1e3).tolist()

    return {
        "series": [
            {
                "id": "isothermal", "name": f"Isothermal (T = {T0_K:.0f} K)",
                "x": V_L.tolist(), "y": P_kPa(P_iso),
                "x_label": "Volume (L)", "y_label": "Pressure (kPa)",
            },
            {
                "id": "adiabatic", "name": f"Adiabatic (γ = {gamma:.2f})",
                "x": V_L.tolist(), "y": P_kPa(P_ad),
                "x_label": "Volume (L)", "y_label": "Pressure (kPa)",
            },
            {
                "id": "isobaric", "name": f"Isobaric (P = {P0/1e3:.1f} kPa)",
                "x": V_L.tolist(), "y": P_kPa(P_isobar),
                "x_label": "Volume (L)", "y_label": "Pressure (kPa)",
            },
            {
                "id": "isochoric", "name": f"Isochoric (V = {V0_L:.1f} L)",
                "x": V_isoV.tolist(), "y": P_kPa(P_range),
                "x_label": "Volume (L)", "y_label": "Pressure (kPa)",
            },
        ],
        "scalars": {
            "initial_pressure_kPa":   round(float(P0 / 1e3), 4),
            "initial_volume_L":       round(float(V0_L), 4),
            "initial_temp_K":         round(float(T0_K), 2),
            "adiabatic_exponent":     round(float(gamma), 4),
            "work_done_iso_J":        round(float(n_mol * _R * T0_K * np.log(V_max_factor)), 2),
            "work_done_ad_J":         round(float((P0 * V0 - P_ad[-1] * V[-1]) / (gamma - 1)), 2),
        },
    }
