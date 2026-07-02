"""Model Registry — capability-based model discovery and routing for local Ollama models."""

from registry.capability import ModelCapability, TASK_TYPE_TO_CAPABILITY, CAPABILITY_TO_TIER
from registry.model_registry import ModelMetadata, BenchmarkEntry, ModelRegistry, get_registry

__all__ = [
    "ModelCapability",
    "TASK_TYPE_TO_CAPABILITY",
    "CAPABILITY_TO_TIER",
    "ModelMetadata",
    "BenchmarkEntry",
    "ModelRegistry",
    "get_registry",
]
