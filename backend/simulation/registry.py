"""Simulation registry — catalog of available physics simulations.

Each SimulationSpec declares the simulation's metadata and parameter schema.
The actual computation function is stored in `fn` and called by SimulationRunner.

Adding a new simulation:
  1. Write the function in simulation/physics/<category>.py
  2. Add a SimulationSpec entry to REGISTRY below.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_MAX_POINTS = 500  # hard cap on data-series length returned to clients


@dataclass
class SimulationParam:
    name: str
    type: str           # "float" | "int" | "bool"
    default: Any
    description: str = ""
    unit: str = ""
    min: Optional[float] = None
    max: Optional[float] = None


@dataclass
class SimulationSpec:
    name: str
    display_name: str
    category: str       # "classical" | "quantum" | "waves" | "thermodynamics"
    description: str
    parameters: List[SimulationParam]
    fn: Callable
    complexity: str = "medium"   # "low" | "medium" | "high"
    output_hint: str = ""        # short hint for frontend rendering


# ── Classical mechanics ────────────────────────────────────────────────────────

def _classical():
    from simulation.physics.classical import (
        projectile_motion, harmonic_oscillator, double_pendulum, three_body,
    )
    return [
        SimulationSpec(
            name="projectile_motion",
            display_name="Projectile Motion",
            category="classical",
            description=(
                "2D trajectory of a projectile under gravity with optional "
                "linear air drag. Uses RK45 numerical integration."
            ),
            complexity="low",
            output_hint="xy-trajectory",
            fn=projectile_motion,
            parameters=[
                SimulationParam("v0",        "float", 30.0,  "Initial speed",          "m/s",     0.1,  500.0),
                SimulationParam("angle_deg", "float", 45.0,  "Launch angle",           "degrees", 0.1,  89.9),
                SimulationParam("mass",      "float", 1.0,   "Projectile mass",        "kg",      0.01, 1000.0),
                SimulationParam("drag",      "float", 0.0,   "Linear drag coefficient","kg/m",    0.0,  10.0),
                SimulationParam("g",         "float", 9.81,  "Gravitational acceleration","m/s²",  0.1,  30.0),
            ],
        ),
        SimulationSpec(
            name="harmonic_oscillator",
            display_name="Damped Harmonic Oscillator",
            category="classical",
            description=(
                "Mass-spring system with optional damping and sinusoidal driving force. "
                "Demonstrates resonance, underdamping, critical damping, and overdamping."
            ),
            complexity="low",
            output_hint="timeseries",
            fn=harmonic_oscillator,
            parameters=[
                SimulationParam("omega0",  "float", 2.0,  "Natural frequency ω₀",  "rad/s", 0.1, 100.0),
                SimulationParam("gamma",   "float", 0.1,  "Damping coefficient γ", "s⁻¹",   0.0, 50.0),
                SimulationParam("F0",      "float", 0.0,  "Driving force amplitude","N",     0.0, 100.0),
                SimulationParam("omega_d", "float", 2.0,  "Driving frequency ω_d", "rad/s", 0.1, 100.0),
                SimulationParam("x0",      "float", 1.0,  "Initial displacement",  "m",    -10.0, 10.0),
                SimulationParam("v0",      "float", 0.0,  "Initial velocity",      "m/s", -50.0, 50.0),
                SimulationParam("t_max",   "float", 20.0, "Simulation duration",   "s",     1.0, 200.0),
            ],
        ),
        SimulationSpec(
            name="double_pendulum",
            display_name="Double Pendulum (Chaotic)",
            category="classical",
            description=(
                "Chaotic double pendulum. Small changes in initial conditions lead to "
                "exponentially diverging trajectories — a hallmark of classical chaos."
            ),
            complexity="medium",
            output_hint="xy-trajectory",
            fn=double_pendulum,
            parameters=[
                SimulationParam("L1",       "float", 1.0,  "Length of rod 1",        "m",     0.1, 5.0),
                SimulationParam("L2",       "float", 1.0,  "Length of rod 2",        "m",     0.1, 5.0),
                SimulationParam("m1",       "float", 1.0,  "Mass of bob 1",          "kg",    0.1, 10.0),
                SimulationParam("m2",       "float", 1.0,  "Mass of bob 2",          "kg",    0.1, 10.0),
                SimulationParam("theta1_0", "float", 120.0,"Initial angle θ₁",       "degrees",-180.0, 180.0),
                SimulationParam("theta2_0", "float", -10.0,"Initial angle θ₂",       "degrees",-180.0, 180.0),
                SimulationParam("t_max",    "float", 10.0, "Simulation duration",    "s",     1.0, 60.0),
            ],
        ),
        SimulationSpec(
            name="three_body",
            display_name="Three-Body Problem",
            category="classical",
            description=(
                "Gravitational three-body problem integrated with RK45. "
                "Default initial conditions are the Chenciner-Montgomery figure-8 "
                "choreography (period ≈ 6.33). Changing masses introduces chaos."
            ),
            complexity="high",
            output_hint="xy-trajectory",
            fn=three_body,
            parameters=[
                SimulationParam("m1",    "float", 1.0,  "Mass of body 1",       "M☉",  0.01, 100.0),
                SimulationParam("m2",    "float", 1.0,  "Mass of body 2",       "M☉",  0.01, 100.0),
                SimulationParam("m3",    "float", 1.0,  "Mass of body 3",       "M☉",  0.01, 100.0),
                SimulationParam("G",     "float", 1.0,  "Gravitational constant","",   0.01, 100.0),
                SimulationParam("t_max", "float", 20.0, "Simulation duration",  "T",   1.0,  200.0),
            ],
        ),
    ]


# ── Quantum mechanics ──────────────────────────────────────────────────────────

def _quantum():
    from simulation.physics.quantum import (
        particle_in_box, quantum_harmonic_oscillator, quantum_tunneling,
    )
    return [
        SimulationSpec(
            name="particle_in_box",
            display_name="Particle in a Box (1D)",
            category="quantum",
            description=(
                "Energy eigenstates of a particle confined in a 1D infinite square well. "
                "Wavefunctions ψₙ and probability densities |ψₙ|² for n=1..N."
            ),
            complexity="low",
            output_hint="wavefunction",
            fn=particle_in_box,
            parameters=[
                SimulationParam("L",        "float", 1e-9, "Box length",             "m",      1e-12, 1e-6),
                SimulationParam("n_levels", "int",   4,    "Number of energy levels","",       1,     10),
                SimulationParam("mass_amu", "float", 1.0,  "Particle mass",          "amu",    0.001, 1000.0),
            ],
        ),
        SimulationSpec(
            name="quantum_harmonic_oscillator",
            display_name="Quantum Harmonic Oscillator",
            category="quantum",
            description=(
                "Wavefunctions and energy levels of the quantum harmonic oscillator "
                "using Hermite polynomial eigenfunctions."
            ),
            complexity="low",
            output_hint="wavefunction",
            fn=quantum_harmonic_oscillator,
            parameters=[
                SimulationParam("omega",    "float", 1e14, "Angular frequency ω",    "rad/s",  1e10, 1e16),
                SimulationParam("mass_amu", "float", 1.0,  "Particle mass",          "amu",    0.001, 1000.0),
                SimulationParam("n_levels", "int",   4,    "Number of levels",       "",       1,     8),
            ],
        ),
        SimulationSpec(
            name="quantum_tunneling",
            display_name="Quantum Tunneling",
            category="quantum",
            description=(
                "Transmission coefficient T(E) for a particle tunneling through a "
                "rectangular potential barrier. Shows T→1 resonances above the barrier."
            ),
            complexity="low",
            output_hint="spectrum",
            fn=quantum_tunneling,
            parameters=[
                SimulationParam("V0_eV",    "float", 2.0,  "Barrier height V₀",     "eV",     0.01, 100.0),
                SimulationParam("a_nm",     "float", 0.5,  "Barrier width a",        "nm",     0.01, 10.0),
                SimulationParam("mass_amu", "float", 1.0,  "Particle mass",          "amu",    0.001, 1000.0),
                SimulationParam("E_max_eV", "float", 4.0,  "Max energy to plot",     "eV",     0.01, 1000.0),
            ],
        ),
    ]


# ── Wave physics ───────────────────────────────────────────────────────────────

def _waves():
    from simulation.physics.waves import (
        wave_interference, standing_waves, doppler_effect,
    )
    return [
        SimulationSpec(
            name="wave_interference",
            display_name="Multi-Slit Interference",
            category="waves",
            description=(
                "Far-field diffraction intensity pattern for N coherent point sources "
                "separated by distance d. Demonstrates single-slit (N=1), double-slit "
                "(N=2), and grating (N>2) patterns."
            ),
            complexity="low",
            output_hint="spectrum",
            fn=wave_interference,
            parameters=[
                SimulationParam("n_slits",      "int",   2,    "Number of slits N",   "",      1,     20),
                SimulationParam("wavelength_nm","float", 500.0,"Wavelength λ",        "nm",    100.0, 2000.0),
                SimulationParam("slit_sep_um",  "float", 10.0, "Slit separation d",  "μm",    0.1,   1000.0),
                SimulationParam("slit_width_um","float", 2.0,  "Slit width a",       "μm",    0.01,  100.0),
                SimulationParam("screen_dist_m","float", 1.0,  "Screen distance L",  "m",     0.01,  10.0),
            ],
        ),
        SimulationSpec(
            name="standing_waves",
            display_name="Standing Waves on a String",
            category="waves",
            description=(
                "Transverse standing wave modes on a string of length L with "
                "fixed endpoints. Shows spatial profiles for modes n=1..N."
            ),
            complexity="low",
            output_hint="wavefunction",
            fn=standing_waves,
            parameters=[
                SimulationParam("L",       "float", 1.0,  "String length",         "m",     0.01, 100.0),
                SimulationParam("tension", "float", 10.0, "String tension T",      "N",     0.01, 1e6),
                SimulationParam("mu",      "float", 0.01, "Linear mass density μ", "kg/m",  1e-6, 10.0),
                SimulationParam("n_modes", "int",   4,    "Number of modes",       "",      1,    10),
            ],
        ),
        SimulationSpec(
            name="doppler_effect",
            display_name="Doppler Effect",
            category="waves",
            description=(
                "Observed frequency as a function of source velocity for a moving "
                "source / moving observer. Includes relativistic Doppler for v → c."
            ),
            complexity="low",
            output_hint="spectrum",
            fn=doppler_effect,
            parameters=[
                SimulationParam("f0",          "float", 440.0, "Source frequency f₀", "Hz",   1.0,  1e9),
                SimulationParam("v_medium",    "float", 343.0, "Wave speed in medium","m/s",  1.0,  3e8),
                SimulationParam("relativistic","bool",  False, "Use relativistic formula","",  None, None),
            ],
        ),
    ]


# ── Thermodynamics ─────────────────────────────────────────────────────────────

def _thermo():
    from simulation.physics.thermo import (
        maxwell_boltzmann, heat_diffusion_1d, ideal_gas_pv,
    )
    return [
        SimulationSpec(
            name="maxwell_boltzmann",
            display_name="Maxwell-Boltzmann Distribution",
            category="thermodynamics",
            description=(
                "Speed distribution f(v) of molecules in an ideal gas at temperature T. "
                "Compares multiple temperatures or particle masses on the same plot."
            ),
            complexity="low",
            output_hint="distribution",
            fn=maxwell_boltzmann,
            parameters=[
                SimulationParam("T_K",      "float", 300.0, "Temperature T",       "K",     1.0,   10000.0),
                SimulationParam("mass_amu", "float", 4.0,   "Molecular mass",      "amu",   0.001, 300.0),
                SimulationParam("T2_K",     "float", 0.0,   "Second temperature (0=off)","K",0.0,  10000.0),
                SimulationParam("T3_K",     "float", 0.0,   "Third temperature (0=off)", "K",0.0,  10000.0),
            ],
        ),
        SimulationSpec(
            name="heat_diffusion_1d",
            display_name="1D Heat Diffusion",
            category="thermodynamics",
            description=(
                "Numerical solution to the 1D heat equation ∂T/∂t = α∂²T/∂x² using "
                "finite differences. Shows temperature profile at multiple time snapshots."
            ),
            complexity="medium",
            output_hint="timeseries",
            fn=heat_diffusion_1d,
            parameters=[
                SimulationParam("L",       "float", 1.0,   "Rod length",            "m",    0.01,  100.0),
                SimulationParam("alpha",   "float", 1.1e-4,"Thermal diffusivity α", "m²/s", 1e-8,  1.0),
                SimulationParam("T_left",  "float", 100.0, "Left boundary temp",    "°C",  -273.0, 5000.0),
                SimulationParam("T_right", "float", 0.0,   "Right boundary temp",   "°C",  -273.0, 5000.0),
                SimulationParam("T_init",  "float", 0.0,   "Initial temperature",   "°C",  -273.0, 5000.0),
                SimulationParam("t_final", "float", 300.0, "Simulation duration",   "s",    1.0,   86400.0),
                SimulationParam("n_snap",  "int",   5,     "Number of time snapshots","",   2,     10),
            ],
        ),
        SimulationSpec(
            name="ideal_gas_pv",
            display_name="Ideal Gas PV Diagram",
            category="thermodynamics",
            description=(
                "Pressure-volume diagram showing isothermal (T=const), adiabatic "
                "(PVᵞ=const), isobaric (P=const), and isochoric (V=const) processes "
                "for an ideal gas."
            ),
            complexity="low",
            output_hint="pv-diagram",
            fn=ideal_gas_pv,
            parameters=[
                SimulationParam("n_mol",   "float", 1.0,   "Amount of gas",         "mol",   0.001, 1000.0),
                SimulationParam("T0_K",    "float", 300.0, "Reference temperature", "K",     1.0,   10000.0),
                SimulationParam("V0_L",    "float", 22.4,  "Reference volume",      "L",     0.001, 10000.0),
                SimulationParam("gamma",   "float", 1.4,   "Heat capacity ratio γ", "",      1.0,   5.0/3),
                SimulationParam("V_max_factor","float",3.0,"V_max / V0",            "",      1.1,   20.0),
            ],
        ),
    ]


# ── Build registry ────────────────────────────────────────────────────────────

def _build_registry() -> Dict[str, SimulationSpec]:
    specs = _classical() + _quantum() + _waves() + _thermo()
    return {s.name: s for s in specs}


# Lazy-initialized so imports don't execute at module load time
_REGISTRY: Optional[Dict[str, SimulationSpec]] = None


def get_registry() -> Dict[str, SimulationSpec]:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _build_registry()
    return _REGISTRY
