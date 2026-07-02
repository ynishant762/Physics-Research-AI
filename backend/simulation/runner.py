"""SimulationRunner — validates parameters and executes simulation functions."""

import asyncio
from typing import Any, Dict, List, Optional

from simulation.registry import SimulationSpec, SimulationParam, get_registry

_DEFAULT_TIMEOUT = 30.0  # seconds


class SimulationValidationError(ValueError):
    """Raised when supplied parameters fail spec validation."""


class SimulationRunner:
    """Runs simulations from the registry safely in a thread pool."""

    # ── Public API ──────────────────────────────────────────────────────────────

    def catalog(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return serialisable metadata for all (or filtered) simulations."""
        registry = get_registry()
        specs = list(registry.values())
        if category:
            specs = [s for s in specs if s.category == category]
        return [self._spec_to_dict(s) for s in specs]

    def get_spec(self, name: str) -> Optional[Dict[str, Any]]:
        """Return metadata for a single simulation, or None if not found."""
        spec = get_registry().get(name)
        return self._spec_to_dict(spec) if spec else None

    async def run(
        self,
        name: str,
        params: Dict[str, Any],
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> Dict[str, Any]:
        """
        Validate params against the spec, then run the simulation in a thread.

        Returns the simulation's dict result, augmented with a `meta` key:
          {"series": [...], "scalars": {...}, "meta": {"name": ..., "params": ...}}

        Raises SimulationValidationError on bad params, asyncio.TimeoutError on timeout.
        """
        registry = get_registry()
        spec = registry.get(name)
        if spec is None:
            raise SimulationValidationError(f"Unknown simulation: '{name}'")

        coerced = self.validate_params(spec, params)

        result = await asyncio.wait_for(
            asyncio.to_thread(spec.fn, **coerced),
            timeout=timeout,
        )

        result["meta"] = {
            "simulation": name,
            "display_name": spec.display_name,
            "category": spec.category,
            "params_used": coerced,
        }
        return result

    # ── Validation ──────────────────────────────────────────────────────────────

    def validate_params(
        self,
        spec: SimulationSpec,
        raw: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Coerce and range-check raw parameter values against a SimulationSpec.

        Unrecognised keys are silently dropped.
        Missing keys fall back to the parameter's default value.
        Returns a dict of coerced kwargs ready to pass to spec.fn(**coerced).
        """
        coerced: Dict[str, Any] = {}
        errors: List[str] = []

        for p in spec.parameters:
            raw_val = raw.get(p.name, p.default)

            try:
                val = self._coerce(p, raw_val)
            except (TypeError, ValueError) as exc:
                errors.append(f"{p.name}: {exc}")
                continue

            range_err = self._check_range(p, val)
            if range_err:
                errors.append(range_err)
                continue

            coerced[p.name] = val

        if errors:
            raise SimulationValidationError(
                f"Parameter validation failed for '{spec.name}': " + "; ".join(errors)
            )
        return coerced

    # ── Helpers ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _coerce(p: SimulationParam, val: Any) -> Any:
        if p.type == "bool":
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.lower() in ("true", "1", "yes")
            return bool(val)
        if p.type == "int":
            return int(float(val))
        if p.type == "float":
            return float(val)
        return val

    @staticmethod
    def _check_range(p: SimulationParam, val: Any) -> Optional[str]:
        if p.type == "bool":
            return None
        if p.min is not None and val < p.min:
            return f"{p.name}={val} is below minimum {p.min}"
        if p.max is not None and val > p.max:
            return f"{p.name}={val} exceeds maximum {p.max}"
        return None

    @staticmethod
    def _spec_to_dict(spec: SimulationSpec) -> Dict[str, Any]:
        return {
            "name": spec.name,
            "display_name": spec.display_name,
            "category": spec.category,
            "description": spec.description,
            "complexity": spec.complexity,
            "output_hint": spec.output_hint,
            "parameters": [
                {
                    "name": p.name,
                    "type": p.type,
                    "default": p.default,
                    "description": p.description,
                    "unit": p.unit,
                    "min": p.min,
                    "max": p.max,
                }
                for p in spec.parameters
            ],
        }


# Module-level singleton
_runner: Optional[SimulationRunner] = None


def get_runner() -> SimulationRunner:
    global _runner
    if _runner is None:
        _runner = SimulationRunner()
    return _runner
