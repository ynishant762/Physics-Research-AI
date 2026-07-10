"""Level 2 — Physics Simulations."""

from physics_engine.simulations import mechanics      # noqa: F401

# Future modules — imported only when available
def _try_import(name: str) -> None:
    try:
        import importlib
        importlib.import_module(f"physics_engine.simulations.{name}")
    except ImportError:
        pass

_try_import("nbody")
_try_import("waves_pde")
_try_import("quantum")
_try_import("statistical")
