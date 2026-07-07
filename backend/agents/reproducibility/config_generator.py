"""Stage 5 — Configuration Generation.

Builds an executable SimConfig from the SimulationPlan + extracted Parameters.

Rules:
  - Every value is tagged with its source (parameter location or "assumed_default")
  - Missing parameters trigger a provenance_note, never a crash
  - Physical constants use known defaults when missing from paper
  - Grid/time parameters get safe defaults if not specified
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from agents.reproducibility.schema import (
    Parameter,
    ParameterType,
    SimConfig,
    SimulationPlan,
    SimType,
)

# ---------------------------------------------------------------------------
# Solver name mapping
# ---------------------------------------------------------------------------

_BACKEND_TO_SOLVER: Dict[str, str] = {
    "rk4_method":               "RK45",
    "euler_method":             "Euler",
    "solve_heat_equation_fd":   "Crank-Nicolson",
    "solve_wave_equation_fd":   "Finite-Difference",
    "solve_poisson_1d":         "Finite-Difference",
    "monte_carlo_integration":  "Monte Carlo",
    "simulate_md":              "Velocity Verlet",
    "solve_fem_1d":             "FEM-Galerkin",
    "simulate_fdtd_2d":         "FDTD-Yee",
    "simulate_nbody":           "Leapfrog",
    "solve_quantum_harmonic_oscillator": "Matrix Diagonalisation",
    "simulate_ising_model":     "Metropolis-Hastings",
    "simulate_fluid":           "Navier-Stokes FD",
    "simulate_projectile":      "Euler",
    "solve_shm":                "Analytical",
    "solve_pendulum":           "RK45",
    "simulate_double_pendulum": "RK45",
    "simulate_random_walk":     "Monte Carlo",
    "simulate_brownian_motion": "Langevin",
    "simulate_wavepacket":      "Split-Operator",
    "solve_infinite_square_well": "Matrix Diagonalisation",
    "solve_quantum_tunneling":  "Transfer Matrix",
    "create_circuit":           "Statevector",
    "simulate_galaxy":          "Leapfrog",
    "simulate_gravitational_orbits": "RK45",
    "simulate_planetary_orbits": "RK45",
    "monte_carlo_integration":  "Monte Carlo",
}

# Known physical-constant defaults (symbol → (value, units))
_PHYSICAL_DEFAULTS: Dict[str, Tuple[float, str]] = {
    "g":     (9.81,          "m/s^2"),
    "G":     (6.674e-11,     "m^3 kg^-1 s^-2"),
    "k_B":   (1.380649e-23,  "J/K"),
    "hbar":  (1.054571817e-34, "J·s"),
    "h":     (6.62607015e-34, "J·s"),
    "c":     (299792458.0,   "m/s"),
    "e":     (1.602176634e-19, "C"),
    "m_e":   (9.1093837015e-31, "kg"),
    "m_p":   (1.67262192369e-27, "kg"),
    "epsilon_0": (8.8541878128e-12, "F/m"),
    "mu_0":  (1.25663706212e-6, "N/A^2"),
    "N_A":   (6.02214076e23, "mol^-1"),
    "R":     (8.314462618,   "J/(mol·K)"),
    "sigma": (5.670374419e-8, "W m^-2 K^-4"),
}

# Time-related parameter name/symbol aliases
_TIME_FINAL_ALIASES  = {"t_final", "t_end", "T", "simulation time", "t_max", "tmax", "tend"}
_TIME_STEP_ALIASES   = {"dt", "time_step", "delta_t", "timestep", "h"}
_TIME_START_ALIASES  = {"t0", "t_start", "t_init", "tstart"}

# Grid-related aliases
_GRID_SIZE_ALIASES   = {"N", "grid_size", "nx", "ny", "nz", "mesh_size", "n_grid", "ngrid"}


# ---------------------------------------------------------------------------
# ConfigGenerator
# ---------------------------------------------------------------------------


class ConfigGenerator:
    """Stage 5: converts a SimulationPlan + Parameters into a runnable SimConfig."""

    def __init__(self) -> None:
        self._provenance_notes: List[str] = []

    # ── Public interface ──────────────────────────────────────────────────────

    def generate(
        self,
        plan: SimulationPlan,
        parameters: List[Parameter],
    ) -> SimConfig:
        """Build a SimConfig from plan + parameters.

        Never raises — missing values are filled with safe defaults and
        recorded in provenance_notes.
        """
        self._provenance_notes = []

        try:
            # Build lookup tables indexed by symbol and name.
            sym_lookup: Dict[str, Parameter] = {}
            name_lookup: Dict[str, Parameter] = {}
            for p in parameters:
                if not p.is_missing:
                    if p.symbol:
                        sym_lookup[p.symbol] = p
                    if p.name:
                        name_lookup[p.name.lower()] = p

            solver = _BACKEND_TO_SOLVER.get(
                plan.backend_function or "", "Generic Solver"
            )

            time_config   = self._build_time_config(sym_lookup, name_lookup)
            grid_config   = self._build_grid_config(sym_lookup, name_lookup)
            initial_conds = self._build_by_type(
                parameters, ParameterType.INITIAL_CONDITION
            )
            boundary_conds = self._build_by_type(
                parameters, ParameterType.BOUNDARY_CONDITION
            )
            main_params   = self._build_main_params(
                parameters, sym_lookup, name_lookup
            )

            query_string  = self._build_query_string(plan, main_params)

            config = SimConfig(
                solver=solver,
                parameters=main_params,
                initial_conditions=initial_conds,
                boundary_conditions=boundary_conds,
                time_config=time_config,
                grid_config=grid_config,
                precision="float64",
                query_string=query_string,
                provenance_notes=list(self._provenance_notes),
            )
            logger.debug(
                f"[config_gen] built SimConfig solver={solver} "
                f"params={len(main_params)} notes={len(self._provenance_notes)}"
            )
            return config

        except Exception as exc:
            logger.warning(f"[config_gen] generate() failed: {exc}")
            return SimConfig(
                provenance_notes=[f"Config generation error: {exc}"]
            )

    def to_yaml(self, config: SimConfig) -> str:
        """Serialise SimConfig to a YAML-style string.

        Uses PyYAML when available; falls back to a manual dict serialisation
        so the method never raises.
        """
        try:
            import yaml  # type: ignore
            data = {
                "solver":             config.solver,
                "precision":          config.precision,
                "query_string":       config.query_string,
                "parameters":         config.parameters,
                "initial_conditions": config.initial_conditions,
                "boundary_conditions": config.boundary_conditions,
                "time_config":        config.time_config,
                "grid_config":        config.grid_config,
                "provenance_notes":   config.provenance_notes,
            }
            return yaml.dump(data, default_flow_style=False, allow_unicode=True)
        except ImportError:
            pass
        except Exception as exc:
            logger.warning(f"[config_gen] yaml.dump failed: {exc}")

        # Manual fallback
        lines: List[str] = []
        lines.append(f"solver: {config.solver!r}")
        lines.append(f"precision: {config.precision!r}")
        lines.append(f"query_string: {config.query_string!r}")
        for section_name, section_data in [
            ("parameters",          config.parameters),
            ("initial_conditions",  config.initial_conditions),
            ("boundary_conditions", config.boundary_conditions),
            ("time_config",         config.time_config),
            ("grid_config",         config.grid_config),
        ]:
            lines.append(f"{section_name}:")
            if section_data:
                for k, v in section_data.items():
                    lines.append(f"  {k}: {v!r}")
            else:
                lines.append("  {}")
        if config.provenance_notes:
            lines.append("provenance_notes:")
            for note in config.provenance_notes:
                lines.append(f"  - {note!r}")
        return "\n".join(lines) + "\n"

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get(
        self,
        sym_lookup: Dict[str, Parameter],
        name_lookup: Dict[str, Parameter],
        *aliases: str,
        default_val: Any,
        default_units: str = "",
        section: str = "",
    ) -> Dict[str, Any]:
        """Look up a parameter by any of its aliases.

        Returns a tagged dict: {value, units, source, confidence}.
        Records a provenance_note when falling back to the default.
        """
        for alias in aliases:
            if alias in sym_lookup:
                p = sym_lookup[alias]
                return {
                    "value":      p.value,
                    "units":      p.units or default_units,
                    "source":     p.location or "paper",
                    "confidence": p.confidence,
                }
            lower_alias = alias.lower()
            if lower_alias in name_lookup:
                p = name_lookup[lower_alias]
                return {
                    "value":      p.value,
                    "units":      p.units or default_units,
                    "source":     p.location or "paper",
                    "confidence": p.confidence,
                }

        # Alias not found — use default.
        label = aliases[0] if aliases else "unknown"
        note = (
            f"{section + ': ' if section else ''}"
            f"'{label}' not found in paper; using assumed_default={default_val}"
        )
        self._provenance_notes.append(note)
        logger.debug(f"[config_gen] {note}")

        # Check known physical constants before returning bare default.
        for alias in aliases:
            if alias in _PHYSICAL_DEFAULTS:
                phys_val, phys_units = _PHYSICAL_DEFAULTS[alias]
                return {
                    "value":      phys_val,
                    "units":      phys_units,
                    "source":     "assumed_default (physical_constant)",
                    "confidence": 0.99,
                }

        return {
            "value":      default_val,
            "units":      default_units,
            "source":     "assumed_default",
            "confidence": 0.0,
        }

    # ── Section builders ──────────────────────────────────────────────────────

    def _build_time_config(
        self,
        sym_lookup: Dict[str, Parameter],
        name_lookup: Dict[str, Parameter],
    ) -> Dict[str, Any]:
        t_end = self._get(
            sym_lookup, name_lookup,
            *_TIME_FINAL_ALIASES,
            default_val=10.0, default_units="s", section="time_config",
        )
        dt = self._get(
            sym_lookup, name_lookup,
            *_TIME_STEP_ALIASES,
            default_val=0.01, default_units="s", section="time_config",
        )
        t_start = self._get(
            sym_lookup, name_lookup,
            *_TIME_START_ALIASES,
            default_val=0.0, default_units="s", section="time_config",
        )
        return {"t_start": t_start, "t_end": t_end, "dt": dt}

    def _build_grid_config(
        self,
        sym_lookup: Dict[str, Parameter],
        name_lookup: Dict[str, Parameter],
    ) -> Dict[str, Any]:
        n_grid = self._get(
            sym_lookup, name_lookup,
            *_GRID_SIZE_ALIASES,
            default_val=100, default_units="", section="grid_config",
        )
        return {"N": n_grid}

    def _build_by_type(
        self,
        parameters: List[Parameter],
        ptype: ParameterType,
    ) -> Dict[str, Any]:
        """Collect all parameters of the given ParameterType into a dict."""
        result: Dict[str, Any] = {}
        for p in parameters:
            if p.param_type == ptype and not p.is_missing and p.value is not None:
                key = p.symbol or p.name or p.param_id
                result[key] = {
                    "value":      p.value,
                    "units":      p.units,
                    "source":     p.location or "paper",
                    "confidence": p.confidence,
                }
        return result

    def _build_main_params(
        self,
        parameters: List[Parameter],
        sym_lookup: Dict[str, Parameter],
        name_lookup: Dict[str, Parameter],
    ) -> Dict[str, Any]:
        """Collect all non-IC, non-BC, non-missing parameters."""
        _skip_types = {ParameterType.INITIAL_CONDITION, ParameterType.BOUNDARY_CONDITION}
        result: Dict[str, Any] = {}
        for p in parameters:
            if p.param_type in _skip_types:
                continue
            if p.is_missing or p.value is None:
                continue
            key = p.symbol or p.name or p.param_id
            result[key] = {
                "value":      p.value,
                "units":      p.units,
                "source":     p.location or "paper",
                "confidence": p.confidence,
            }
        return result

    def _build_query_string(
        self,
        plan: SimulationPlan,
        main_params: Dict[str, Any],
    ) -> str:
        """Build a natural-language query string for PhysicsSimulationAgent."""
        if not plan.backend_function:
            return f"simulate {plan.sim_type.value}"

        # Use up to the first three parameters in the query for brevity.
        param_items = list(main_params.items())[:3]
        param_str = ", ".join(
            f"{k}={v['value']}" for k, v in param_items
            if isinstance(v, dict) and v.get("value") is not None
        )
        base = f"simulate {plan.sim_type.value}"
        if param_str:
            return f"{base} with {param_str}"
        return base
