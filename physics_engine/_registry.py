"""
Global TOOL_REGISTRY manifest for the Physics Engine.

Every public function registers itself here so the agent's tool-calling
layer can discover, route, and invoke the correct method from a
natural-language request.

Schema for each entry
---------------------
{
    "name"        : str  — unique snake_case identifier,
    "module"      : str  — importable dotted path,
    "description" : str  — one-sentence description for the LLM,
    "equation"    : str  — governing equation in LaTeX,
    "category"    : str  — top-level grouping,
    "parameters"  : {
        "<param_name>": {
            "type"        : "float" | "int" | "bool" | "str" | "array",
            "description" : str,
            "default"     : any,       # optional
            "min"         : number,    # optional
            "max"         : number,    # optional
            "unit"        : str,       # optional
        },
        ...
    },
    "returns"     : str  — description of PhysicsResult fields populated,
    "callable"    : callable | None  — populated at import time,
}
"""

from __future__ import annotations
from typing import Any, Callable

TOOL_REGISTRY: dict[str, dict[str, Any]] = {}


def register(
    name: str,
    description: str,
    equation: str,
    category: str,
    parameters: dict[str, dict],
    returns: str,
    fn: Callable | None = None,
) -> None:
    """Add an entry to TOOL_REGISTRY. Called by each module at import time."""
    TOOL_REGISTRY[name] = {
        "name": name,
        "description": description,
        "equation": equation,
        "category": category,
        "parameters": parameters,
        "returns": returns,
        "callable": fn,
    }


def registry_manifest() -> list[dict[str, Any]]:
    """Return a JSON-serialisable list of all registered tools (no callables)."""
    out = []
    for entry in TOOL_REGISTRY.values():
        e = {k: v for k, v in entry.items() if k != "callable"}
        out.append(e)
    return out
