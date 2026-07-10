"""
Physics Engine — computational backend for the PhysicsAI platform.

Import the TOOL_REGISTRY to get a complete manifest of every callable
method with its parameter schema, suitable for feeding to an LLM tool-
calling layer.

    from physics_engine import TOOL_REGISTRY, registry_manifest
"""

from physics_engine._registry import TOOL_REGISTRY, registry_manifest  # noqa: F401

# Trigger registration of all Level-1 and Level-2 tools
import physics_engine.numerical_methods  # noqa: F401
import physics_engine.simulations        # noqa: F401
import physics_engine.computational_physics  # noqa: F401
import physics_engine.advanced               # noqa: F401

__version__ = "0.1.0"
