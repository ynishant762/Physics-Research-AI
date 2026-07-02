"""Physics simulation engine — registry, runner, and physics modules."""

from simulation.registry import get_registry, SimulationSpec, SimulationParam
from simulation.runner import SimulationRunner

__all__ = ["get_registry", "SimulationSpec", "SimulationParam", "SimulationRunner"]
