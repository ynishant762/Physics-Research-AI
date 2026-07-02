"""Quantum mechanics simulations — particle in box, QHO, tunneling."""

import numpy as np
from typing import Any, Dict, List

_MAX_PTS = 500
_HBAR  = 1.054571817e-34   # J·s
_ME    = 9.1093837015e-31  # kg  (electron mass)
_AMU   = 1.66053906660e-27 # kg  (atomic mass unit)
_EV    = 1.602176634e-19   # J   (electron volt)


def _ds(arr: np.ndarray, n: int = _MAX_PTS) -> List[float]:
    if len(arr) <= n:
        return arr.tolist()
    idx = np.round(np.linspace(0, len(arr) - 1, n)).astype(int)
    return arr[idx].tolist()


# ── Particle in a box (1D infinite square well) ────────────────────────────────

def particle_in_box(
    L: float = 1e-9,
    n_levels: int = 4,
    mass_amu: float = 1.0,
) -> Dict[str, Any]:
    """
    Normalised wavefunctions ψₙ(x) = √(2/L)·sin(nπx/L) and energies
    Eₙ = n²π²ℏ²/(2mL²) for an infinite square well of width L.
    """
    m    = mass_amu * _AMU
    x    = np.linspace(0, L, _MAX_PTS)
    E0   = np.pi**2 * _HBAR**2 / (2 * m * L**2)   # ground state energy (J)

    series   = [{"id": "x_axis", "name": "x-axis",
                  "x": (x * 1e9).tolist(), "y": [0.0] * len(x),
                  "x_label": "Position (nm)", "y_label": ""}]
    energies_eV: List[float] = []

    for n in range(1, n_levels + 1):
        E_n  = n**2 * E0
        psi  = np.sqrt(2 / L) * np.sin(n * np.pi * x / L)
        prob = psi**2
        # Offset wavefunction vertically by its energy level for clarity
        E_eV = float(E_n / _EV)
        energies_eV.append(round(E_eV, 6))

        series.append({
            "id": f"psi_{n}", "name": f"ψ_{n}",
            "x": _ds(x * 1e9), "y": _ds(psi * np.sqrt(L)),  # dimensionless
            "x_label": "Position (nm)", "y_label": "ψₙ (normalised)",
        })
        series.append({
            "id": f"prob_{n}", "name": f"|ψ_{n}|²",
            "x": _ds(x * 1e9), "y": _ds(prob * L),
            "x_label": "Position (nm)", "y_label": "|ψₙ|² L (dimensionless)",
        })

    return {
        "series": series,
        "scalars": {
            "ground_state_energy_eV": energies_eV[0],
            "energy_levels_eV":       energies_eV,
            "E_ratio_n2_n1":          round(energies_eV[1] / energies_eV[0], 4) if n_levels > 1 else None,
        },
    }


# ── Quantum harmonic oscillator ────────────────────────────────────────────────

def quantum_harmonic_oscillator(
    omega: float = 1e14,
    mass_amu: float = 1.0,
    n_levels: int = 4,
) -> Dict[str, Any]:
    """
    Hermite-polynomial eigenstates of the QHO.
    Characteristic length: x₀ = √(ℏ/mω). Energy: Eₙ = ℏω(n + ½).
    """
    from scipy.special import hermite, factorial

    m    = mass_amu * _AMU
    x0   = np.sqrt(_HBAR / (m * omega))   # characteristic length (m)
    E_hw = _HBAR * omega / _EV             # ℏω in eV

    # Plot over ±4 x₀
    xi   = np.linspace(-5.0, 5.0, _MAX_PTS)  # dimensionless coordinate
    x_nm = xi * x0 * 1e9                     # physical positions in nm

    series: List[Dict] = []
    energies_eV: List[float] = []

    for n in range(n_levels):
        E_eV = float((n + 0.5) * E_hw)
        energies_eV.append(round(E_eV, 8))

        # ψₙ(ξ) = (2ⁿn!√π)^(-½) H_n(ξ) exp(-ξ²/2)
        Hn   = hermite(n)
        norm = 1.0 / np.sqrt(2**n * float(factorial(n)) * np.sqrt(np.pi))
        psi  = norm * Hn(xi) * np.exp(-xi**2 / 2)
        prob = psi**2

        series.append({
            "id": f"psi_{n}", "name": f"ψ_{n} (n={n})",
            "x": x_nm.tolist(), "y": psi.tolist(),
            "x_label": "Position (nm)", "y_label": "ψₙ (arb. units)",
        })
        series.append({
            "id": f"prob_{n}", "name": f"|ψ_{n}|² (n={n})",
            "x": x_nm.tolist(), "y": prob.tolist(),
            "x_label": "Position (nm)", "y_label": "|ψₙ|² (arb. units)",
        })

    # Classical turning points for each level
    turning_pts = [float(np.sqrt(2 * (n + 0.5)) * x0 * 1e9) for n in range(n_levels)]

    return {
        "series": series,
        "scalars": {
            "hbar_omega_eV":           round(E_hw, 8),
            "energy_levels_eV":        energies_eV,
            "zero_point_energy_eV":    energies_eV[0],
            "char_length_nm":          round(float(x0 * 1e9), 6),
            "classical_turning_pts_nm": [round(x, 4) for x in turning_pts],
        },
    }


# ── Quantum tunneling (rectangular barrier) ────────────────────────────────────

def quantum_tunneling(
    V0_eV: float = 2.0,
    a_nm: float = 0.5,
    mass_amu: float = 1.0,
    E_max_eV: float = 4.0,
) -> Dict[str, Any]:
    """
    Transmission coefficient T(E) for a particle incident on a rectangular barrier.

    Below barrier (E < V₀):  T = [1 + V₀²sinh²(κa)/(4E(V₀−E))]⁻¹
    Above barrier (E > V₀):  T = [1 + V₀²sin²(k′a)/(4E(E−V₀))]⁻¹
    where κ = √(2m(V₀−E))/ℏ,  k′ = √(2m(E−V₀))/ℏ
    """
    m   = mass_amu * _AMU
    V0  = V0_eV  * _EV
    a   = a_nm   * 1e-9

    E_arr = np.linspace(1e-4 * V0, E_max_eV * _EV, _MAX_PTS)
    T_arr = np.zeros_like(E_arr)

    for i, E in enumerate(E_arr):
        if E < V0:
            kappa = np.sqrt(2 * m * (V0 - E)) / _HBAR
            arg   = kappa * a
            # Use asinh trick to avoid overflow for large arg
            if arg > 100:
                sinh2 = np.exp(2 * arg) / 4
            else:
                sinh2 = np.sinh(arg)**2
            denom = 1 + V0**2 * sinh2 / (4 * E * (V0 - E))
        else:
            kp  = np.sqrt(2 * m * (E - V0)) / _HBAR
            denom = 1 + V0**2 * np.sin(kp * a)**2 / (4 * E * max(E - V0, 1e-30 * _EV))
        T_arr[i] = 1.0 / denom

    E_eV = E_arr / _EV

    # Classical limit: T=0 for E<V0, T=1 for E>V0
    T_classical = np.where(E_eV >= V0_eV, 1.0, 0.0)

    return {
        "series": [
            {
                "id": "transmission", "name": "Quantum T(E)",
                "x": E_eV.tolist(), "y": T_arr.tolist(),
                "x_label": "Energy (eV)", "y_label": "Transmission coefficient T",
            },
            {
                "id": "classical", "name": "Classical limit",
                "x": E_eV.tolist(), "y": T_classical.tolist(),
                "x_label": "Energy (eV)", "y_label": "Transmission coefficient T",
            },
        ],
        "scalars": {
            "barrier_height_eV":     V0_eV,
            "barrier_width_nm":      a_nm,
            "T_at_half_V0":          round(float(T_arr[len(T_arr) // 4]), 6),
            "T_at_V0":               round(float(T_arr[np.argmin(np.abs(E_eV - V0_eV))]), 6),
            "tunneling_prob_percent": round(float(T_arr[len(T_arr) // 4]) * 100, 4),
        },
    }
