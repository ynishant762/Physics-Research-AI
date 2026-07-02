"""Capability enum, task-type bridge, and tier mapping for the Model Registry."""

from enum import Enum
from typing import Dict


class ModelCapability(str, Enum):
    REASONING     = "reasoning"
    CODING        = "coding"
    TEACHING      = "teaching"
    EXTRACTION    = "extraction"
    SUMMARIZATION = "summarization"
    PLANNING      = "planning"
    VISION        = "vision"
    MATHEMATICS   = "mathematics"
    RERANKING     = "reranking"
    EMBEDDING     = "embedding"
    VERIFICATION  = "verification"


# Bridge from the existing ModelRouter task_type strings to new capability enum.
# Agents that already pass task_type= to ollama_chat() are automatically mapped.
TASK_TYPE_TO_CAPABILITY: Dict[str, ModelCapability] = {
    "hypothesis":        ModelCapability.REASONING,
    "contradiction":     ModelCapability.REASONING,
    "synthesis":         ModelCapability.REASONING,
    "reasoning":         ModelCapability.REASONING,
    "report_writing":    ModelCapability.SUMMARIZATION,
    "extraction":        ModelCapability.EXTRACTION,
    "review":            ModelCapability.VERIFICATION,
    "structural_check":  ModelCapability.VERIFICATION,
    "gap_discovery":     ModelCapability.REASONING,
    "relevance_scoring": ModelCapability.EXTRACTION,
    "classification":    ModelCapability.EXTRACTION,
    "formatting":        ModelCapability.SUMMARIZATION,
    "json_parsing":      ModelCapability.EXTRACTION,
    "deep":              ModelCapability.REASONING,
    "balanced":          ModelCapability.EXTRACTION,
    "fast":              ModelCapability.EXTRACTION,
}

# Preferred tier for each capability — used when bridging into the existing ModelRouter.
CAPABILITY_TO_TIER: Dict[ModelCapability, str] = {
    ModelCapability.REASONING:     "deep",
    ModelCapability.PLANNING:      "deep",
    ModelCapability.VERIFICATION:  "deep",
    ModelCapability.MATHEMATICS:   "deep",
    ModelCapability.TEACHING:      "balanced",
    ModelCapability.SUMMARIZATION: "balanced",
    ModelCapability.CODING:        "balanced",
    ModelCapability.EXTRACTION:    "balanced",
    ModelCapability.VISION:        "balanced",
    ModelCapability.RERANKING:     "fast",
    ModelCapability.EMBEDDING:     "fast",
}
